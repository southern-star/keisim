"""Round 15: visible-only light labels, the 5th light class, priority crossings without lights, signal heads off."""
import numpy as np
import torch

from keipilot.data import SEG_LAMP, TL_ARROW, visible_tl
from keipilot.model import KeiPilot
from keisim.config import SEM, town_config
from keisim.render.meshes import StaticScene
from keisim.roadnet import Town


def test_visible_tl():
    blank = np.zeros((80, 160), np.uint8)
    red = blank.copy()
    red[5, 5] = SEM["tl_red"]
    green = blank.copy()
    green[5, 6] = SEM["tl_green"]
    assert visible_tl(3, False, [red]) == 3                  # no light ahead
    assert visible_tl(0, False, [blank, blank]) == 3         # a red no camera shows
    assert visible_tl(0, False, [blank, red]) == 0           # seen by the second camera
    assert visible_tl(1, False, [red]) == 3                  # yellow, only a red lamp in view (another head)
    assert visible_tl(2, True, [green]) == TL_ARROW          # under a lit arrow, its green lamp seen
    assert visible_tl(2, True, [red]) == 3
    assert SEG_LAMP[TL_ARROW] == SEM["tl_green"]


def test_tl_head_grows_from_four_classes():
    old = KeiPilot(pretrained=False, n_cams=2)
    new = KeiPilot(pretrained=False, n_cams=2, n_tl=5)
    missing = new.load_compatible(old.state_dict())
    assert not missing
    w_old, w_new = old.state_dict()["tl_head.1.weight"], new.state_dict()["tl_head.1.weight"]
    assert torch.equal(w_new[:4], w_old) and torch.equal(w_new[4], w_old[0])     # the arrow starts as red


def test_unsignalized_towns():
    base, same = Town(7, town_config("twophase")), Town(7, town_config("twophase"))
    cfg = town_config("twophase")
    cfg.unsignalized = 0.5
    un = Town(7, cfg)
    assert [J.signalized for J in base.junctions] == [J.signalized for J in same.junctions]
    assert len(base.stop_sign_posts) == 0
    # the layout, the buildings and the other junctions' timings are those of unsignalized 0
    assert [tuple(J.pos) for J in un.junctions] == [tuple(J.pos) for J in base.junctions]
    assert [(b["x"], b["y"]) for b in un.buildings] == [(b["x"], b["y"]) for b in base.buildings]
    off = [J for J in un.junctions if len(J.arms) >= 3 and not J.signalized]
    assert off and len(un.stop_sign_posts) > 0
    for J0, J1 in zip(base.junctions, un.junctions):
        if J1.signalized:
            assert J0.offset == J1.offset and J0.green == J1.green
    for J in off:
        for arm in J.arms:
            for lid in arm["ins"]:
                assert un.lanes[lid].signal is None


def test_signal_heads_none():
    t = Town(3, town_config("twophase"))
    n_large = len(StaticScene(t, "large").faces["nv"])
    n_real = len(StaticScene(t, "real").faces["nv"])
    n_none = len(StaticScene(t, "none").faces["nv"])
    assert n_large == n_real > n_none
