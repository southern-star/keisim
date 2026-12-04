"""The camera-pixel memory as one more display of the live page (serve_reality_closed_loop.py --pixel-memory).

'memory384' is the display measured in the closed loop as memory384/once
(time_reality_pixel_memory_closed_loop.py): the compiled memory under the 384 head fitted on it, with the release's
background repair and vehicle-edge depth after it, the reference picture of a view drawn once a tick.
"""
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keireality import pixel_memory
from eval_reality_pixel_memory import BASE
from time_reality_pixel_memory_closed_loop import MemoryRuntime

HEAD = ROOT / "runs/reality/pixel_memory/fit384/Mr3/head.pt"
RELEASE = "https://github.com/southern-star/keisim/releases/tag/keireality-pixel-memory-rm3"
MODE = "memory384"


class LiveMemoryRuntime(MemoryRuntime):
    def __init__(self, head=HEAD):
        head = Path(head)
        if not head.is_file():
            raise FileNotFoundError(f"カメラ画素メモリの仕上げの重みがありません: {head}\n"
                                    f"プレリリース {RELEASE} の pixel-memory-384-head.pt をこの場所に置いてください。")
        super().__init__(head, pixel_memory.PixelMemoryCompiled)
        self.methods[MODE] = BASE
        start = perf_counter()
        self.display(MODE)                       # compiles the memory now, not when the first drive starts
        self.built_s = perf_counter() - start

    def display(self, mode):
        return super().display(MODE + "/once" if mode == MODE else mode)
