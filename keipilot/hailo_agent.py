"""KeiPilot Mc's convolutions on the Raspberry Pi's Hailo-8L (docs/raspi_hailo_design.md; docs/raspi.md "Hailo-8L").

scripts/hailo_split.py cuts the driving-only ONNX into a head (the two cameras' ResNet-18 and proj3 / proj4, one
image) and a tail (the rest); scripts/hailo_compile.py makes the head a HEF with the graph's normalization inside, so
the Hailo takes the RGB uint8 image as it is.

  HailoHead   the head HEF through HailoRT's InferModel: the rig's K images in one call (a batch of K)
  OnnxHead    the fp32 head ONNX on ONNX Runtime with HailoHead's run(): a stand-in where there is no Hailo (tests)
  HailoAgent  OnnxAgent with its session's run split into the head (HailoHead) and the tail (ONNX Runtime); the rest
              of act() (stand_m, the inputs, decode_speed, the safety layers, the follower) is OnnxAgent's own

hailo_platform (the system's python3-hailort, Python 3.13 on the Pi: ~/keisim/.venv-hailo) is imported only when a
HailoHead is made, so the module loads anywhere.
"""
from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import numpy as np

from keisim.control import PlanFollower

from .onnx_agent import OnnxAgent, file_sha256
from .safety import STAND_CAP

# the graph's own preprocessing (m.mean, m.std after /255), as scripts/hailo_split.py's json records it
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def normalize(rgb):
    """The rig's RGB uint8 images (K of (H,W,3)) -> the fp32 head's input (K,3,H,W), as the source graph computes it
    (/255, - mean, / std): to run the ONNX head on ONNX Runtime beside the Hailo's."""
    x = np.stack([np.asarray(im).transpose(2, 0, 1) for im in rgb]).astype(np.float32)
    return ((x / np.float32(255.0)) - MEAN[None, :, None, None]) / STD[None, :, None, None]


class HailoHead:
    def __init__(self, hef_path, n_cams=2, timeout_ms=1000):
        """hef_path: a head of scripts/hailo_compile.py (one RGB uint8 image (H,W,3) in, proj3 and proj4 out).
        n_cams: the images of one call (the rig's cameras), run as one batch."""
        from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice
        params = VDevice.create_params()
        # the default (no scheduler) leaves the network group inactive: InferModel.run fails with
        # HAILO_STREAM_NOT_ACTIVATED and runs nothing (docs/raspi.md H0)
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self.path, self.n_cams, self.timeout_ms = hef_path, n_cams, timeout_ms
        self._device = None                                         # the physical device, for its temperature
        self.vdevice = VDevice(params)
        self.model = self.vdevice.create_infer_model(hef_path)
        self.model.set_batch_size(n_cams)
        for o in self.model.outputs:
            o.set_format_type(FormatType.FLOAT32)                   # dequantized on the host
        if len(self.model.inputs) != 1 or len(self.model.outputs) != 2:
            raise ValueError(f"{hef_path}: not a head (inputs {self.model.input_names}, outputs "
                             f"{self.model.output_names})")
        self.input_name = self.model.inputs[0].name
        self.input_shape = tuple(self.model.inputs[0].shape)        # (H, W, 3)
        # the compiler renames the outputs: proj3 is the larger map (stride 16), proj4 the smaller (stride 32)
        outs = sorted(self.model.outputs, key=lambda o: -int(np.prod(o.shape[:2])))
        self.names = {"proj3": outs[0].name, "proj4": outs[1].name}
        self.configured = self.model.configure()
        self.bindings, self.buffers = [], []
        for _ in range(n_cams):
            b = self.configured.create_bindings()
            bufs = {k: np.empty(self.model.output(n).shape, np.float32) for k, n in self.names.items()}
            for k, n in self.names.items():
                b.output(n).set_buffer(bufs[k])
            self.bindings.append(b)
            self.buffers.append(bufs)

    def run(self, rgb):
        """rgb: the rig's K images, (H,W,3) uint8 RGB each, in its order -> {"proj3": (K,C,h,w), "proj4": (K,C,h,w)}
        float32, NCHW as the tail takes them (the Hailo gives each image's maps as (h,w,C))."""
        if len(rgb) != self.n_cams:
            raise ValueError(f"the head runs {self.n_cams} images at a time (got {len(rgb)})")
        for b, im in zip(self.bindings, rgb):
            im = np.ascontiguousarray(im, dtype=np.uint8)
            if im.shape != self.input_shape:
                raise ValueError(f"an image of {im.shape}, the head takes {self.input_shape}")
            b.input(self.input_name).set_buffer(im)
        self.configured.run(self.bindings, self.timeout_ms)
        return {k: np.stack([bufs[k] for bufs in self.buffers]).transpose(0, 3, 1, 2) for k in self.names}

    def info(self):
        return {"hef": self.path, "input": [self.input_name, list(self.input_shape)],
                "outputs": {k: [n, list(self.model.output(n).shape)] for k, n in self.names.items()},
                "n_cams": self.n_cams}

    def temperature(self):
        """The chip's temperature (deg C, the hotter of its two sensors), read through the VDevice this process holds
        (another process cannot open the device while it is held); None if it cannot be read."""
        try:
            if self._device is None:
                self._device = self.vdevice.get_physical_devices()[0]
            t = self._device.control.get_chip_temperature()
            return round(float(max(t.ts0_temperature, t.ts1_temperature)), 1)
        except Exception:
            return None

    def close(self):
        self._device = None
        if self.configured is not None:
            self.configured.shutdown()
            self.configured = None
        if self.vdevice is not None:
            self.vdevice.release()
            self.vdevice = None


class OnnxHead:
    """The fp32 head (scripts/hailo_split.py's head ONNX) behind HailoHead's run(): the same images in, the same maps
    out, on ONNX Runtime. Where there is no Hailo: HailoAgent with it gives the source ONNX's outputs exactly."""

    def __init__(self, onnx_path, n_cams=2, threads=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        self.path, self.n_cams = onnx_path, n_cams
        self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        shape = self.session.get_inputs()[0].shape                  # (1, 3, H, W)
        self.input_shape = (int(shape[2]), int(shape[3]), 3)

    def run(self, rgb):
        x = normalize(rgb)
        maps = [self.session.run(["proj3", "proj4"], {"x": x[k:k + 1]}) for k in range(len(x))]
        return {"proj3": np.concatenate([m[0] for m in maps]), "proj4": np.concatenate([m[1] for m in maps])}

    def info(self):
        return {"head_onnx": self.path, "n_cams": self.n_cams}

    def close(self):
        self.session = None


def split_json_of(tail_path):
    """scripts/hailo_split.py's json beside its tail (<name>_tail.onnx -> <name>_split.json)."""
    d, f = os.path.split(os.path.abspath(tail_path))
    stem = f[:-len("_tail.onnx")] if f.endswith("_tail.onnx") else os.path.splitext(f)[0]
    return os.path.join(d, f"{stem}_split.json")


class HailoAgent(OnnxAgent):
    """KeiPilot Mc with its head on the Hailo-8L (docs/raspi_hailo_design.md 4.5): OnnxAgent's act / plan / reset /
    set_safety / feeds / decode as they are, the images handed over as RGB uint8 (the Hailo's input; the head HEF has
    the normalization inside), and infer() running the head on the Hailo, then the tail on ONNX Runtime. act()'s ms
    gets head and tail (their sum and the hand-over are infer). info() (the LAN link's hello) is the source model's
    inputs and outputs, so that a PC's RemoteAgent sees the same model, with backend "hailo" and the three files'
    sha256: hef_sha256, tail_sha256 and source_sha256 (the ONNX the head and tail were cut from, which a PC's --shadow
    runs). sha256 is the HEF's (a PC's --shadow does not take it for the source model's)."""

    def __init__(self, hef_path, tail_path, split_json=None, brake_hold=False, red_hold=False, yield_hold=None,
                 start_hold=False, threads=None, providers=None, head=None):
        """hef_path: scripts/hailo_compile.py's head HEF; tail_path: scripts/hailo_split.py's tail ONNX, checked
        against its split json (split_json; default beside the tail). head: a stand-in for HailoHead (OnnxHead)."""
        import onnxruntime as ort
        self.split_json = split_json or split_json_of(tail_path)
        with open(self.split_json) as f:
            self.meta = json.load(f)
        self.tail_sha256 = file_sha256(tail_path)
        if self.tail_sha256 != self.meta["tail_sha256"]:
            raise ValueError(f"{tail_path} is not the tail {self.split_json} describes (sha256)")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
        self.path, self.hef_path, self.threads = tail_path, hef_path, threads
        self.session = ort.InferenceSession(tail_path, so, providers=providers or ["CPUExecutionProvider"])
        n, (h, w) = int(self.meta["n_cams"]), self.meta["image_hw"]
        self.head = head if head is not None else HailoHead(hef_path, n)
        if tuple(self.head.input_shape) != (h, w, 3):
            raise ValueError(f"the head takes {self.head.input_shape}, the split's images are {(h, w, 3)}")
        tail_inputs = {i.name: list(i.shape) for i in self.session.get_inputs()}
        self.cond_inputs = [k for k in tail_inputs if k not in ("proj3", "proj4")]
        # the source model's inputs (what feeds() makes and a PC's RemoteAgent reads), the tail's outputs
        self.inputs = {"imgs": [1, n, 3, h, w], **{k: tail_inputs[k] for k in self.cond_inputs}}
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.model = SimpleNamespace(n_cams=n, image_hw=(int(h), int(w)), speed_input="speed" in self.inputs,
                                     mem_input="stand" in self.inputs, route_input="route" in self.inputs,
                                     aux_yield="yield_tta" in self.outputs, history=False, seg=False,
                                     n_tl=int(self.session.get_outputs()[self.outputs.index("tl_probs")].shape[-1]))
        self.follower = PlanFollower()
        self.set_safety(brake_hold, red_hold, yield_hold, start_hold)
        self.stand_m = STAND_CAP
        self._sha = None

    @property
    def sha256(self):
        if self._sha is None:
            self._sha = file_sha256(self.hef_path) if os.path.exists(self.hef_path) else None
        return self._sha

    def _images(self, rgb_bgr):
        """The rig's BGR observation images -> RGB uint8 (H,W,3) each, in its order (the head HEF's input)."""
        ims = rgb_bgr if isinstance(rgb_bgr, (list, tuple)) else [rgb_bgr]
        return [np.ascontiguousarray(np.asarray(b)[:, :, ::-1], dtype=np.uint8) for b in ims]

    def infer(self, names, feeds, ms=None):
        t0 = time.perf_counter()
        maps = self.head.run(feeds["imgs"])
        t1 = time.perf_counter()
        out = self.session.run(names, {"proj3": maps["proj3"], "proj4": maps["proj4"],
                                       **{k: feeds[k] for k in self.cond_inputs}})
        if ms is not None:
            ms["head"], ms["tail"] = (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3
        return out

    def info(self):
        import onnxruntime as ort
        try:
            import hailo_platform
            hailort = getattr(hailo_platform, "__version__", None)
        except ImportError:
            hailort = None
        return {"model": f"{os.path.basename(self.hef_path)} + {os.path.basename(self.path)}", "sha256": self.sha256,
                "n_cams": self.model.n_cams, "inputs": self.inputs, "outputs": self.outputs,
                "onnxruntime": ort.__version__, "providers": self.session.get_providers(), "threads": self.threads,
                "backend": "hailo" if isinstance(self.head, HailoHead) else "onnx_head",
                "hailort": hailort, "hef": os.path.basename(self.hef_path), "hef_sha256": self.sha256,
                "tail": os.path.basename(self.path), "tail_sha256": self.tail_sha256,
                "source": self.meta["source"], "source_sha256": self.meta["source_sha256"]}

    def health(self):
        """What the LAN link's health adds for this agent (AgentServer, every second): the Hailo's temperature
        ({"hailo_c": deg C or None}); {} with a stand-in head."""
        t = getattr(self.head, "temperature", None)
        return {"hailo_c": t()} if callable(t) else {}

    def close(self):
        self.head.close()
