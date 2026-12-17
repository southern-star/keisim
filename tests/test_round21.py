"""Round 21: both halves collect with the wait point 2 m back and agree on the Mac's set names."""
import re
from pathlib import Path

ROUNDS = Path(__file__).resolve().parent.parent / "docs" / "multicam" / "rounds"

def _names(text):
    m = re.search(r'SETS=(?:\$\{SETS:-)?"([^"]+)"', text)
    return m.group(1).split()

def test_set_names_agree():
    mac = (ROUNDS / "round21.sh").read_text()
    gpu = (ROUNDS / "round21_gpu.sh").read_text()
    assert _names(mac) == _names(gpu)
    for n in _names(mac):                      # each set the 3060 PC waits for is collected on the Mac
        assert f"col {n} " in mac

def test_every_set_waits_back():
    mac = (ROUNDS / "round21.sh").read_text()
    gpu = (ROUNDS / "round21_gpu.sh").read_text()
    assert 'WB="--expert_wait_back 2"' in mac and 'G="$WB ' in mac
    for line in re.findall(r"^\s*col mc_r21_\S+ .*$", mac, re.M):
        assert "$WB" in line or "$G" in line, line
    assert re.search(r'^B=".*--expert_wait_back 2"', gpu, re.M)

def test_models():
    mac = (ROUNDS / "round21.sh").read_text()
    gpu = (ROUNDS / "round21_gpu.sh").read_text()
    for t in (mac, gpu):
        assert "M21=runs/keipilot_mc21p/last.pt" in t and "mc20p" not in t and "mc_r20_" not in t
    assert "--out runs/keipilot_mc22p" in gpu and "--init $M21" in gpu
