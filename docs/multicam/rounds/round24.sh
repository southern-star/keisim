#!/bin/bash
# Two-machine round 24 (mc22p -> mc25p), the Mac mini's half: round 23's training again with another loss, no new
# data (docs/roadmap.md 2q). mc24p missed 39 % of the held-out give-way moments (mc22p 46 %, the gate 31 %), and as
# many on the frames it was trained on. Its yield head is one number under an L1 loss, which reads "nobody" wherever
# a car is less likely than not; on left turns a car comes in 13 % of the labelled frames (right turns 38 %).
# --give_soon 3 splits the reading: does a car arrive within 5 s (those frames count 3 times), and when.
#   KEI_REMOTE_DIR=workspace/ClaudeDesktop/20261025_MultiCam bash docs/multicam/rounds/round24.sh 2>&1 | tee -a logs/round24.log
# 0. checks: same commit on both machines, mc22p, mc24p and the held-out sets here; start round24_gpu.sh there
# 1. wait for the training there (about 50 min), pull mc25p (DONE: sha256 of last.pt)
# 2. the gate (runs/twopc/gate_r24.txt, .json): at most GATE of the held-out moments missed, and a car read where
#    nobody comes on at most FALSE of the approaches. The script ends here either way; no evaluation
# Markers in the log: R24_CHECKS_DONE, R24_PULL_DONE, R24_GATE_OK or R24_GATE_STOP, MC_ROUND24_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--give_soon" scripts/train.py && grep -q "def give_soon_loss" keipilot/model.py \
    && grep -q "false alarm {t_}" tools/give_read_report.py || { echo "not the code of round 24"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r24 KEI_DEVICE=mps
M22=runs/keipilot_mc22p/last.pt
M24=runs/keipilot_mc24p/last.pt
M25=runs/keipilot_mc25p/last.pt
GATE=${GATE:-0.31} FALSE=${FALSE:-0.10}
HO="data/ho9_gw_sapporo data/ho9_gw_nishioi"     # the held-out sets: never in a training
mkdir -p runs/twopc

# ---- 0. checks
same_code || exit 1
for m in keipilot_mc22p keipilot_mc24p; do sha256_check runs/$m/DONE || { echo "no $m here"; exit 1; }; done
for d in $HO; do ls $d/*.npz >/dev/null 2>&1 || { echo "no $d here (the gate's held-out sets)"; exit 1; }; done
remote_bg round24_gpu "bash docs/multicam/rounds/round24_gpu.sh" || exit 1
echo R24_CHECKS_DONE

# ---- 1. mc25p
[ -f runs/keipilot_mc25p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc25p/DONE round24_gpu || exit 1
[ -f $M25 ] && sha256_check runs/keipilot_mc25p/DONE || stage pull pull_run runs/keipilot_mc25p || exit 1
echo R24_PULL_DONE

# ---- 2. the gate
[ -s runs/twopc/gate_r24.json ] || { stage gate uv run python tools/give_read_report.py report --sets $HO \
    --ckpt $M22 $M24 $M25 --device mps --json runs/twopc/gate_r24.json > runs/twopc/gate_r24.txt \
    || { rm -f runs/twopc/gate_r24.json; exit 1; }; }
cat runs/twopc/gate_r24.txt
gate=$(uv run python -c "import json; r = json.load(open('runs/twopc/gate_r24.json'))['keipilot_mc25p']; print('ok' if r['all'][0] <= $GATE and r['false alarm'][0] <= $FALSE else 'stop')")
case "$gate" in
  ok) echo R24_GATE_OK;;
  stop) echo "mc25p: more than $GATE missed or more than $FALSE false alarms"; echo R24_GATE_STOP;;
  *) echo "no reading of runs/twopc/gate_r24.json"; exit 1;;
esac
echo MC_ROUND24_DONE
