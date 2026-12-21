"""Round 22: round 21's recipe with the give-way stops weighted; both halves agree on the Mac's set names."""
import re
from pathlib import Path

ROUNDS = Path(__file__).resolve().parent.parent / "docs" / "multicam" / "rounds"

def _names(text):
    m = re.search(r'SETS=(?:\$\{SETS:-)?"([^"]+)"', text)
    return m.group(1).split()

def test_set_names_agree():
    mac = (ROUNDS / "round22.sh").read_text()
    gpu = (ROUNDS / "round22_gpu.sh").read_text()
    assert _names(mac) == _names(gpu)
    for n in _names(mac):                      # each set the 3060 PC waits for is collected on the Mac
        assert f"col {n} " in mac

def test_every_set_waits_back():
    mac = (ROUNDS / "round22.sh").read_text()
    gpu = (ROUNDS / "round22_gpu.sh").read_text()
    assert 'WB="--expert_wait_back 2"' in mac and 'G="$WB ' in mac
    for line in re.findall(r"^\s*col mc_r22_\S+ .*$", mac, re.M):
        assert "$WB" in line or "$G" in line, line
    assert re.search(r'^B=".*--expert_wait_back 2"', gpu, re.M)

def test_models():
    mac = (ROUNDS / "round22.sh").read_text()
    gpu = (ROUNDS / "round22_gpu.sh").read_text()
    for t in (mac, gpu):
        assert "M22=runs/keipilot_mc22p/last.pt" in t and "mc21p" not in t and "mc_r21_" not in t
        assert "MC21P" not in t and "MC22P_DONE" not in t      # the end markers name the new model
    assert "--out runs/keipilot_mc23p" in gpu and "--init $M22" in gpu


def test_give_stops_weighted_in_training_only():
    mac = (ROUNDS / "round22.sh").read_text()
    gpu = (ROUNDS / "round22_gpu.sh").read_text()
    assert "--give_stop_share 0.08" in gpu and "--give_stop_share" not in mac.replace(
        'grep -q -- "--give_stop_share" scripts/train.py', "").split("set -x", 1)[1]
