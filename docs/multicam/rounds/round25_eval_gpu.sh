#!/bin/bash
# Two-machine round 25, the full evaluation of mc26p, the RTX 3060 PC's half (round25_eval.sh on the Mac starts it over
# ssh; it can also be started by hand). Round 23's KeiView suites (parked first, with step logs too), Sapporo in
# KeiView and the curve courses. mc22p's results of round 21 on this PC are the baseline, but for Sapporo: label
# version 9 changed the real towns, so mc22p is run there again (about 1.3 h).
# KeiView needs the desktop's display: stay logged in on the desktop. Every step skips what is already there.
# Wall times: runs/twopc/times_gpu.tsv. Markers in the log: R25E_KV_MC26P_DONE, MC_ROUND25_EVAL_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--step_log" scripts/evaluate.py && grep -q -- "--start_hold" scripts/curve_test.py \
    && grep -q "side_left_waits" keisim/config.py && [ -x tools/twopc/gpu_run.sh ] \
    || { echo "not the code of round 25"; exit 1; }
# the KeiView jobs start node: over ssh (bash -lc) ~/.bashrc's nvm set-up is not read (tools/twopc/README.md)
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView jobs would stop"; exit 1; }
# the KeiView jobs draw on the desktop's display: over ssh (bash -lc) DISPLAY and XAUTHORITY are not set
if [ -z "${DISPLAY:-}" ]; then
  eval "$(systemctl --user show-environment 2>/dev/null | grep -E '^(DISPLAY|XAUTHORITY)=' | sed 's/^/export /')"
fi
[ -n "${DISPLAY:-}" ] || { echo "no desktop display (log in on the desktop): KeiView would render in software"; exit 1; }
echo "KeiView display: DISPLAY=$DISPLAY XAUTHORITY=${XAUTHORITY:-}"
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r25e
M22=runs/keipilot_mc22p/last.pt M26=runs/keipilot_mc26p/last.pt
for m in keipilot_mc22p keipilot_mc26p; do sha256sum -c runs/$m/DONE || { echo "no $m"; exit 1; }; done
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc runs/eval/steplog runs/eval/curve runs/eval/label9/osm_sapporo runs/steps/gpu

kvsap() {   # kvsap TAG CKPT: Sapporo in KeiView, 60 routes, under label version 9
  local e f
  for e in 100 200 300; do
    f=runs/eval/label9/osm_sapporo/$1$([ $e = 100 ] || echo _ep$e)_keiview_pat3
    [ -f $f.json ] || $GPU uv run scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview --workers 3 \
        --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 --out $f.json || return 1
  done
}
kv() {   # kv TAG CKPT: round 21's KeiView suites, long3c left to the Mac and Sapporo to kvsap; parked, hidden_right and crosswalks with step logs
  local TAG=$1 E="$GPU uv run scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview --workers 3" s sl
  local o=runs/eval/$TAG
  s=parked; [ -f ${o}_${s}_keiview.json ] || $E --suite $s --step_log runs/steps/gpu/${TAG}_${s}_keiview --out ${o}_${s}_keiview.json || return 1
  for s in unsig_kv unsig_sub_kv; do [ -f ${o}_${s}_keiview.json ] || $E --suite $s --out ${o}_${s}_keiview.json || return 1; done
  for s in bigjunction hidden_right arrows crosswalks ramp_routes suburban; do
    sl=""; case $s in hidden_right|crosswalks) sl="--step_log runs/steps/gpu/${TAG}_${s}_keiview";; esac
    [ -f ${o}_${s}_keiview.json ] || $E --suite $s $sl --out ${o}_${s}_keiview.json || return 1
  done
  [ -f ${o}_long3c_dense_keiview.json ] || $E --suite long3c --dense --out ${o}_long3c_dense_keiview.json || return 1
}
steplog_kv() {   # steplog_kv TAG CKPT: crosswalks in KeiView with step logs, only if round 21 left none
  local f=runs/eval/steplog/$1_crosswalks_keiview.json
  [ -d runs/steps/gpu/$1_crosswalks_keiview ] || [ -f $f ] || $GPU uv run scripts/evaluate.py --agent model \
      --ckpt $2 $L --renderer keiview --workers 3 --suite crosswalks \
      --step_log runs/steps/gpu/$1_crosswalks_keiview --out $f
}
curve() {   # curve NAME CKPT: round 11's curve courses
  local n=$1 C="$GPU uv run scripts/curve_test.py --agent model --ckpt $2 $L --tp ahead" ep
  [ -f runs/eval/curve/${n}_weak_keiview.json ] && return
  for ep in 0 1 2 3; do $C --weather noon --episode $ep --variants weak weak_lines --tag ${n}_weak_ep$ep || return 1; done
  $C --weather noon --variants weak weak_lines --guardrail_light flat --tag ${n}_weak_flat || return 1
  for ep in 0 1 2 3; do $C --weather noon --episode $ep --variants nolines_guard nolines_guard_nobld lines_guard \
      --tag ${n}_curve_ep$ep || return 1; done
  $C --renderer keiview --variants weak --tag ${n}_weak_keiview || return 1
}
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
stage eval_kv kv keipilot_mc26p_$H $M26 || exit 1
stage eval_kvsap kvsap keipilot_mc26p_$H $M26 || exit 1
stage curve curve mc26p $M26 || exit 1
stage base_kvsap kvsap keipilot_mc22p_$H $M22 || exit 1
stage base_steplog_kv steplog_kv keipilot_mc22p_$H $M22 || exit 1
echo R25E_KV_MC26P_DONE
echo MC_ROUND25_EVAL_GPU_DONE
