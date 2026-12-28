"""The yield head in two parts (train.py --give_soon, docs/roadmap.md 2q): whether a car with priority arrives within
5 s, and when."""
import torch
from test_future_aux import run_train, write_set

from keipilot.model import GIVE_SOON, YIELD_TTA_MAX, KeiPilot, compute_loss, give_soon_loss
from keisim.traffic import YIELD_GAP

CFG = dict(pretrained=False, speed_input=True, mem_input=True, aux_yield=True)
NAN = float("nan")


def inputs(n=3):
    torch.manual_seed(1)
    return (torch.randint(0, 256, (n, 3, 160, 320), dtype=torch.uint8), torch.arange(n) % 3,
            torch.tensor([[14.0, -4.0]] * n)), dict(speed=torch.full((n,), 3.0), stand_m=torch.full((n,), 2.0))


def test_the_gap_is_the_experts():
    assert GIVE_SOON == YIELD_GAP


def test_reading_is_the_arrival_only_where_a_car_is_read():
    torch.manual_seed(0)
    old, new = KeiPilot(**CFG), KeiPilot(aux_soon=True, **CFG)
    missing = new.load_compatible(old.state_dict())
    assert missing and all(k.startswith("aux_soon_head") for k in missing)
    old.eval(), new.eval()
    a, kw = inputs()
    with torch.no_grad():
        ref = old(*a, **kw)
        assert "yield_soon" not in ref
        for bias, want in ((50.0, ref["yield_tta"]), (-50.0, torch.full((3,), YIELD_TTA_MAX))):
            new.aux_soon_head[-1].bias.fill_(bias)
            out = new(*a, **kw)
            assert torch.allclose(out["yield_tta"], want, atol=1e-5)
        for k in ("path", "speed_logits", "tl_logits"):         # the plan is the old model's
            assert torch.equal(out[k], ref[k])
    assert not KeiPilot(pretrained=False, aux_soon=True).aux_soon         # without the yield head: nothing to split


def test_an_unlikely_car_is_read_with_the_weight_and_not_with_l1():
    """The same picture, a car 3 s away in 3 frames of 10: the L1 reading settles on nobody, the weighted one on it."""
    lab = torch.tensor([3.0] * 3 + [YIELD_TTA_MAX] * 7)
    one = torch.nn.Parameter(torch.tensor(5.5))
    soon, when = torch.nn.Parameter(torch.tensor(0.0)), torch.nn.Parameter(torch.tensor(5.5))
    opt = torch.optim.Adam([one, soon, when], lr=0.05)
    for _ in range(600):
        loss = torch.nn.functional.smooth_l1_loss(one.expand(10), lab) \
            + give_soon_loss(soon.expand(10), when.expand(10), lab, 3.0)[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert one > 7.0
    assert abs(torch.sigmoid(soon).item() - 9 / 16) < 0.02 and abs(when.item() - 3.0) < 0.1


def test_loss_skips_frames_without_a_label():
    torch.manual_seed(0)
    m = KeiPilot(aux_soon=True, **CFG)
    a, kw = inputs()
    out = m(*a, **kw)
    batch = {"path": torch.zeros(3, 10, 2), "speed": torch.zeros(3), "tl": torch.zeros(3, dtype=torch.long)}
    loss, logs = compute_loss(m, out, dict(batch, yield_tta=torch.tensor([2.5, NAN, 8.0])), w_aux=1.0, give_soon=3.0)
    want = give_soon_loss(out["yield_soon"][[0, 2]], out["yield_when"][[0, 2]], torch.tensor([2.5, 8.0]), 3.0)[0]
    assert abs(logs["aux"] - want.item()) < 1e-5
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.aux_soon_head.parameters())
    loss, logs = compute_loss(m, m(*a, **kw), dict(batch, yield_tta=torch.tensor([8.0, NAN, 8.0])), w_aux=1.0, give_soon=3.0)
    loss.backward()                                             # nobody comes: no arrival to learn, still a finite loss
    assert torch.isfinite(loss) and logs["when"] == 0.0
    _, logs = compute_loss(m, m(*a, **kw), dict(batch, yield_tta=torch.full((3,), NAN)), w_aux=1.0)
    assert "aux" not in logs


def test_train_and_drive(tmp_path):
    eps = [(1, 70 + k, [(s, False) for s in range(0, 40, 2)]) for k in range(6)]
    write_set(tmp_path / "d", eps, cams=2)
    _, ck, _ = run_train(tmp_path / "d", tmp_path / "off")
    assert "aux_soon" not in ck["model_cfg"] and not any(k.startswith("aux_soon") for k in ck["model"])
    log, ck, _ = run_train(tmp_path / "d", tmp_path / "on", "--give_soon", "3", "--init", str(tmp_path / "off" / "last.pt"))
    assert ck["model_cfg"]["aux_soon"] is True and "aux_soon_head.0.weight" in log
    from keipilot.agent import KeiPilotAgent, load_model
    assert load_model(str(tmp_path / "on" / "last.pt"), "cpu").aux_soon
    KeiPilotAgent(str(tmp_path / "on" / "last.pt"), "cpu", yield_hold=True)
