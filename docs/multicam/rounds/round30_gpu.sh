#!/bin/bash
# Two-machine round 30, the RTX 3060 PC's half (round30.sh on the Mac starts it over ssh; it can also be started by
# hand). mc26p -> mc31p: round 28's scenes, trained as long as round 27's mc28p (docs/roadmap.md 2v).
# 1. mc31p: mc29p's sets, weights and settings (read from its last.pt), from mc26p's weights, 20 x 200k samples instead
#    of 4 x 200k, about 4 h 15 min; runs/keipilot_mc31p/DONE (sha256 of last.pt)
# 2. mc31p on the 40 KeiView routes with parked cars (2.5 km and 600 m), about 1 h 20 min; step logs in runs/steps/gpu/
# The gate and the results are the Mac's. train.py cannot resume: a crash costs the whole training. KeiView needs the
# desktop's display: stay logged in on the desktop.
# Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R30_TRAIN_DONE, R30_KV31_DONE, MC_ROUND30_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--go_as" tools/round28_gate.py && [ -f tools/round27_gate.py ] && [ -x tools/twopc/gpu_run.sh ] \
    || { echo "not the code of round 30"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView jobs would stop"; exit 1; }
# over ssh (bash -lc) DISPLAY and XAUTHORITY are not set
if [ -z "${DISPLAY:-}" ]; then
  eval "$(systemctl --user show-environment 2>/dev/null | grep -E '^(DISPLAY|XAUTHORITY)=' | sed 's/^/export /')"
fi
[ -n "${DISPLAY:-}" ] || { echo "no desktop display (log in on the desktop): KeiView would render in software"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r30
M26=runs/keipilot_mc26p/last.pt         # the init, as mc27p's, mc28p's and mc29p's
M29=runs/keipilot_mc29p/last.pt         # the list of sets, their weights and the settings
for m in mc26p mc29p; do sha256sum -c runs/keipilot_$m/DONE || { echo "no keipilot_$m"; exit 1; }; done
# round 28's sets as mc29p saw them: collected at this commit
SETS="mc_r28_pk_rt_expert mc_r28_pk_tp_expert mc_r28_pk_rt_dagger_mc27p mc_r28_pk_tp_dagger_mc27p"
C28=a205c852711d202e9ef0f7f4a6dda4b26a9225ae
for n in $SETS; do
  [ "$(cat data/$n/.done)" = $C28 ] || { echo "data/$n is not round 28's (commit $C28)"; exit 1; }
done
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
mkdir -p logs/twopc runs/twopc runs/eval runs/steps/gpu

# ---- 1. mc31p
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M29', map_location='cpu')['args']['$1']))"; }
train() {
  local D W T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $M26 --out runs/keipilot_mc31p --epochs 20 \
      --samples_per_epoch 200000 $T --dir_weight $W || return 1
  uv run python tools/round27_gate.py recipe --base $M29 --new runs/keipilot_mc31p/last.pt --differ out epochs || return 1
  mark_run runs/keipilot_mc31p
}
[ -f runs/keipilot_mc31p/DONE ] || stage train train || exit 1
echo R30_TRAIN_DONE

# ---- 2. the gate's KeiView routes, as round28_gpu.sh
kv_parked() {
  local T=keipilot_mc31p_$H
  local E="$GPU uv run scripts/evaluate.py --agent model --ckpt runs/keipilot_mc31p/last.pt $L --renderer keiview --workers 3 --suite parked"
  [ -f runs/eval/${T}_parked_keiview.json ] || $E --step_log runs/steps/gpu/${T}_parked_keiview \
      --out runs/eval/${T}_parked_keiview.json || return 1
  [ -f runs/eval/${T}_parked_600m_keiview.json ] || $E --route_length 600 --max_steps 4000 \
      --step_log runs/steps/gpu/${T}_parked_600m_keiview --out runs/eval/${T}_parked_600m_keiview.json
}
stage kv_mc31p kv_parked || exit 1
echo R30_KV31_DONE
echo MC_ROUND30_GPU_DONE
