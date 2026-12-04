import math
from pathlib import Path
import re

import torch

from keireality.geometry import orbit_camera, view_pose
from keireality.pixel_memory import (CAMS, PixelMemory, PixelMemoryDrive, PixelMemoryFast, PixelMemoryLean,
                                     remember_reference)
from keisim.config import SEM

MEMORY = dict(step=1.0, keys=3, policy="sticky", closer=1.5, plane=True, despeckle=True, safe_px=1.0)
SIZE = (64, 128)


def scene(memory, tick):
    """A level road under the cameras and a wall across it 30 m ahead of the start; one car-shaped patch of moving class."""
    h, w = CAMS[0].height // 2, CAMS[0].width // 2
    directions = memory.directions[:, ::2, ::2]                                    # the depth cells' lines of sight
    height = memory.origins[:, 2].view(2, 1, 1)
    road = height / (-directions[..., 2]).clamp_min(1e-3)
    wall = (30. - .6 * tick - memory.origins[:, 0].view(2, 1, 1)) / directions[..., 0].clamp_min(1e-3)
    depth = torch.where((directions[..., 2] < -.02) & (road < wall), road, wall)
    depth = torch.where(directions[..., 0] > .05, depth, torch.zeros_like(depth))  # nothing beside or behind the car
    logits = torch.full((2, max(SEM.values()) + 1, h, w), -4.)
    ground = (directions[..., 2] < -.02) & (road < wall)
    logits[:, SEM["road"]][ground] = 4.
    logits[:, SEM["building"]][~ground] = 4.
    logits[:, SEM["vehicle"], h // 2:h // 2 + 6, w // 2:w // 2 + 8] = 9.
    generator = torch.Generator().manual_seed(tick)
    colors = torch.rand(2, 3, CAMS[0].height // 8, CAMS[0].width // 8, generator=generator)
    colors = torch.nn.functional.interpolate(colors, size=(CAMS[0].height, CAMS[0].width), mode="bilinear", align_corners=False)
    return colors[None], depth[None], logits[None]


def drive(kinds, ticks=10):
    memories = [kind("cpu", **MEMORY) for kind in kinds]
    views = [torch.tensor(view_pose(orbit_camera(angle)))[None] for angle in (0, 18)]
    allowed = torch.ones(SIZE, dtype=torch.bool)
    allowed[20:30, 50:70] = False
    pictures = []
    for tick in range(ticks):
        observation = scene(memories[0], tick)
        row = []
        for memory in memories:
            memory.observe(*observation, 7, .1 * tick, (.6, .0, .004))
            row.append([memory.render(view, SIZE, history_allowed=allowed) for view in views])
        pictures.append(row)
    return memories, pictures


def test_the_batched_memory_draws_the_reference_picture():
    memories, pictures = drive((PixelMemory, PixelMemoryFast))
    assert len(memories[0].keys) == MEMORY["keys"] and memories[0].keys[0].time > .15   # the oldest key frames were dropped
    drawn = 0
    for reference, fast in pictures:
        for (rgb0, covered0, now0), (rgb1, covered1, now1) in zip(reference, fast):
            assert torch.equal(covered0, covered1) and torch.equal(now0, now1)
            assert ((rgb0 - rgb1).abs() * covered0).max() < 1e-5               # the same arithmetic, batched
            drawn += int((covered0 & ~now0).sum())
    assert drawn > 2000                                                            # older frames did fill pixels


def test_the_lean_memory_draws_the_same_picture_up_to_rounding():
    _, pictures = drive((PixelMemory, PixelMemoryLean))
    differ = wrong = both = 0
    for reference, lean in pictures:
        for (rgb0, covered0, _), (rgb1, covered1, _) in zip(reference, lean):
            differ += int((covered0 != covered1).sum())
            shared = (covered0 & covered1)[0, 0]
            wrong += int(((rgb0 - rgb1).abs().amax(1)[0][shared] > 2 / 255).sum())
            both += int(shared.sum())
    assert both > 20000
    assert differ <= .001 * both and wrong <= .001 * both


def test_a_new_drive_starts_with_an_empty_memory():
    memory = PixelMemoryLean("cpu", **MEMORY)
    view = torch.tensor(view_pose(orbit_camera(0)))[None]
    for tick in range(4):
        memory.observe(*scene(memory, tick), 7, .1 * tick, (.6, .0, .0))
    memory.observe(*scene(memory, 0), 8, 0., (0., 0., 0.))
    assert not memory.keys and not memory.recent
    fresh = PixelMemoryLean("cpu", **MEMORY)
    fresh.observe(*scene(fresh, 0), 8, 0., (0., 0., 0.))
    for a, b in zip(memory.render(view, SIZE), fresh.render(view, SIZE)):
        assert torch.equal(a, b)


def test_warming_up_leaves_no_trace():
    memory, fresh = PixelMemoryLean("cpu", **MEMORY), PixelMemoryLean("cpu", **MEMORY)
    view = torch.tensor(view_pose(orbit_camera(0)))[None]
    memory.warm(view, SIZE)
    for tick in range(3):
        for m in (memory, fresh):
            m.observe(*scene(m, tick), 7, .1 * tick, (.6, .0, .0))
    for a, b in zip(memory.render(view, SIZE), fresh.render(view, SIZE)):
        assert torch.equal(a, b)


class Reference:
    def __init__(self):
        self.calls = 0

    def observe(self, *args):
        pass

    def render(self, view, *, return_reference=False):
        self.calls += 1
        result = (view + self.calls, "semantic", "support", "rgb")
        return result if return_reference else result[:3]


def test_the_reference_picture_of_a_view_is_drawn_once_a_tick():
    reference = remember_reference(Reference())
    view, other = torch.zeros(1, 11), torch.zeros(1, 11)
    first = reference.render(view)
    assert reference.render(view)[0] is first[0] and len(first) == 3
    assert len(reference.render(view, return_reference=True)) == 4
    assert reference.render(other)[0] is not first[0]                  # another tensor is another view, even if equal
    reference.observe(None, 7, .1, (0., 0., 0.))
    assert reference.render(view)[0] is not first[0]                   # a new tick: drawn again


def test_the_memory_stands_where_the_base_display_stood():
    class Base:
        control = type("Control", (), dict(reference=Reference(), encoded=None))()

        def observe(self, features, episode, t, delta):
            self.control.encoded = (features["colors"], None)

        def render(self, view, slot=0):
            return torch.full((1, 3, *SIZE), .25)

    class Detail:
        def eval(self):
            return self

    memory = PixelMemoryDrive(Base(), Detail(), "cpu", guard=False, kind=PixelMemoryLean, **MEMORY)
    colors, depth, logits = scene(memory.memory, 0)
    memory.observe(dict(colors=colors, estimated_depth=depth, source_logits=logits), 7, 0., (0., 0., 0.))
    out = memory.render(torch.tensor(view_pose(orbit_camera(0)))[None])
    assert memory.control is Base.control
    covered = memory.cover[0, 0]
    assert 0 < int(covered.sum()) < covered.numel()
    assert torch.all(out[0, :, ~covered] == .25)                       # the base shows where no camera pixel is held
    assert math.isfinite(float(out.sum()))


def test_the_live_page_names_the_display_the_server_offers():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    mode = re.search(r'^MODE = "(\w+)"$', (scripts / "reality_pixel_memory_live.py").read_text(encoding="utf-8"), re.M).group(1)
    page = (scripts / "reality_closed_loop.html").read_text(encoding="utf-8")
    assert f'info.modes.includes("{mode}")' in page and f'new Option(names.{mode},"{mode}")' in page
    assert re.search(rf'\b{mode}:"[^"]+"', page)                                    # its name in the menu
    assert "--pixel-memory" in (scripts / "serve_reality_closed_loop.py").read_text(encoding="utf-8")
