#!/bin/bash
# Two-machine pilot round 16p, the RTX 3060 PC's half (the Mac mini's half, round16p.sh, starts this one over ssh;
# it can also be started by hand). mc16 -> mc17p on the left drift on one-way residential roads without white edge
# lines (KeiSim, Nishi-Oi: +1.08 m; the data comes from the Mac, round16p.sh).
# 0. KeiView sets on the training box osm_tky_w, off by default (KV_EXPERT, KV_DAGGER: frames, default 0): the drift
#    to be fixed is KeiSim's, KeiView sets would hold the training back on this PC, and with two renderers' new data
#    it would not be clear which set moved the offset. KeiView's own drift (the Hills slope) is for a later round.
# 1. wait for the Mac's data sets (data/NAME/.done), then train mc17p (round 15's settings, 4 x 200k samples) through
#    tools/twopc/gpu_run.sh (the GPU lock, waiting for the GPU's memory, up to 6 tries after a GPU out-of-memory);
#    runs/keipilot_mc17p/DONE (sha256 of last.pt) when train.py exited 0
# 2. mc17p's KeiView suites (round 15's) and curve courses
# 3. the same for mc16 with --start_hold, once (the baseline: the earlier KeiView results are without it)
# Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R16P_KV_COLLECT_DONE, R16P_DATA_THERE, R16P_TRAIN_DONE, R16P_KV_MC17P_DONE, R16P_KV_MC16_DONE, MC_ROUND16P_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--tl_visible" scripts/train.py && grep -q -- "--start_hold" scripts/evaluate.py \
    && grep -q -- "--start_hold" scripts/curve_test.py \
    && [ -x tools/twopc/gpu_run.sh ] || { echo "not the code of round 16p"; exit 1; }
# the KeiView jobs start node: over ssh (bash -lc) ~/.bashrc's nvm set-up is not read (tools/twopc/README.md)
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView suites would stop"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r16p
M16=runs/keipilot_mc16/last.pt          # mc16's training checkpoint (the release keipilot_mc.pt is a half-precision
[ -f $M16 ] || { echo "no $M16"; exit 1; }   # export of it); the Mac copies it for its DAgger and evaluation
SETS=${SETS:-"mc_r16p_tky_noedge_expert mc_r16p_tky_noedge_dagger_mc16 mc_r16p_tky_dagger_mc16"}     # the Mac's
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc

# ---- 0. KeiView sets
KV_EXPERT=${KV_EXPERT:-0} KV_DAGGER=${KV_DAGGER:-0}
B="--rig wide_narrow --osm_towns osm_tky_w:35.612,139.704,35.623,139.717 --jam_fixes 1 --ego_patience 3"
B="$B --episodes_per_town 2 --renderer keiview --workers 3"
G="--mode dagger --ckpt $M16 --device cuda --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
KV_SETS=""
col() {   # col NAME FRAMES ARGS...: collect.py into data/NAME once (FRAMES 0: skipped); .done holds the commit
  local n=$1 f=$2; shift 2
  [ "$f" -gt 0 ] || return 0
  KV_SETS="$KV_SETS $n"
  [ -f data/$n/.done ] && return
  $GPU uv run scripts/collect.py $B "$@" --frames $f --out data/$n || return 1
  git rev-parse HEAD > data/$n/.done
}
collect_kv() {
  col mc_r16p_tky_kv_expert $KV_EXPERT --seed 4103 || return 1
  col mc_r16p_tky_kv_dagger_mc16 $KV_DAGGER $G --seed 4104
}
if [ $((KV_EXPERT + KV_DAGGER)) -gt 0 ]; then stage collect_kv collect_kv || exit 1; fi
echo R16P_KV_COLLECT_DONE

# ---- 1. mc17p
wait_data() {
  local n
  for n in $SETS; do
    until [ -f data/$n/.done ]; do sleep "$KEI_POLL"; done
    [ "$(cat data/$n/.done)" = "$(git rev-parse HEAD)" ] \
        || { echo "data/$n was collected at $(cat data/$n/.done), this is $(git rev-parse HEAD)"; return 1; }
  done
}
[ -f runs/keipilot_mc17p/DONE ] || stage wait_data wait_data || exit 1
echo R16P_DATA_THERE
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M16', map_location='cpu')['args']['$1']))"; }
train() {
  local D W n T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  for n in $SETS $KV_SETS; do D="$D data/$n"; W="$W data/$n=2"; done
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible"
  $GPU uv run scripts/train.py --data $D --init $M16 --out runs/keipilot_mc17p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W && mark_run runs/keipilot_mc17p
}
[ -f runs/keipilot_mc17p/DONE ] || stage train train || exit 1
echo R16P_TRAIN_DONE

# ---- 2., 3. KeiView suites and curve courses
kv() {   # kv TAG CKPT: round 15's KeiView suites
  local TAG=$1 E="$GPU uv run scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview --workers 3" s e f
  local o=runs/eval/$TAG
  for s in unsig_kv unsig_sub_kv; do [ -f ${o}_${s}_keiview.json ] || $E --suite $s --out ${o}_${s}_keiview.json || return 1; done
  for s in hidden_right arrows parked crosswalks bigjunction long3c ramp_routes suburban; do
    [ -f ${o}_${s}_keiview.json ] || $E --suite $s --out ${o}_${s}_keiview.json || return 1
  done
  [ -f ${o}_long3c_dense_keiview.json ] || $E --suite long3c --dense --out ${o}_long3c_dense_keiview.json || return 1
  for e in 100 200 300; do
    f=runs/eval/osm_sapporo/${TAG}$([ $e = 100 ] || echo _ep$e)_keiview_pat3
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 --out $f.json || return 1
  done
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
stage eval_kv kv keipilot_mc17p_$H runs/keipilot_mc17p/last.pt || exit 1
stage curve curve mc17p runs/keipilot_mc17p/last.pt || exit 1
echo R16P_KV_MC17P_DONE
stage base_kv kv keipilot_mc16_$H $M16 || exit 1
stage base_curve curve mc16s $M16 || exit 1        # mc16s: mc16 with --start_hold (runs/eval/curve/mc16_* are without)
echo R16P_KV_MC16_DONE
echo MC_ROUND16P_GPU_DONE
