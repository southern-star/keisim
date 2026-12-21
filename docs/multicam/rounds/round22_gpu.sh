#!/bin/bash
# Two-machine round 22, the RTX 3060 PC's half (the Mac mini's half, round22.sh, starts this one over ssh; it can
# also be started by hand). mc22p -> mc23p, round 21's recipe with the give-way stops weighted (docs/roadmap.md 2o):
# train.py --give_stop_share 0.08 raises the frames near a give-way stop (the expert's target at most 0.5 m/s with a
# give-way reason while the car moves, and the frames within 1.5 s of one) to 8 % of the samples and prints how many
# there are before training. Every set waits 2 m back (--expert_wait_back 2), as in round 21.
# 0. KeiView sets (mc22p's DAgger, while the Mac collects the KeiSim sets): signalised right turns in big-junction
#    towns with people at the zebras past them and the red-light frames in focus, 6k (KV_CW); two-phase towns'
#    random routes (left and right turns) with the same people, 4k (KV_CWL); Sapporo's training boxes, priority
#    crossings in focus, 4k (KV_GW). FRAMES 0 leaves a set out.
# 1. wait for the Mac's data sets (data/NAME/.done), then train mc23p = mc22p + the new sets (weight 2), round 21's
#    settings and --give_stop_share 0.08, 4 x 200k samples, through tools/twopc/gpu_run.sh;
#    runs/keipilot_mc23p/DONE (sha256 of last.pt).
# 2. mc23p's KeiView suites (round 21's, long3c on the Mac; hidden_right and crosswalks with step logs) and the
#    curve courses. mc22p's results of round 21 on this PC are the baseline (runs/eval/keipilot_mc22p_*_keiview,
#    curve/mc22p_*, runs/steps/gpu/*mc22p*_keiview).
# KeiView needs the desktop's display: started over ssh, DISPLAY and XAUTHORITY are not set and KeiView renders in
# software (round 17: about 10x slower, restarted by hand). This script takes them from the desktop session
# (systemctl --user show-environment) and stops if there is none; stay logged in on the desktop for the round.
# Every step skips what is already there. Wall times: runs/twopc/times_gpu.tsv. Markers in the log:
# R22_KV_COLLECT_DONE, R22_DATA_THERE, R22_TRAIN_DONE, R22_KV_MC23P_DONE, MC_ROUND22_GPU_DONE.
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--tl_visible" scripts/train.py && grep -q -- "--start_hold" scripts/evaluate.py \
    && grep -q -- "--start_hold" scripts/curve_test.py && grep -q -- "--via_right" scripts/collect.py \
    && grep -q -- "--stopped_keep" scripts/collect.py && grep -q -- "--step_log" scripts/evaluate.py \
    && grep -q -- "--focus_priority" scripts/collect.py && grep -q -- "--focus_crosswalk" scripts/collect.py \
    && [ -x tools/twopc/gpu_run.sh ] && grep -q -- "--expert_wait_back" scripts/collect.py \
    && grep -q "def relabel_wait_back" keipilot/data.py && grep -q -- "--give_stop_share" scripts/train.py \
    || { echo "not the code of round 22"; exit 1; }
# the KeiView jobs start node: over ssh (bash -lc) ~/.bashrc's nvm set-up is not read (tools/twopc/README.md)
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView jobs would stop"; exit 1; }
# the KeiView jobs draw on the desktop's display: over ssh (bash -lc) DISPLAY and XAUTHORITY are not set
if [ -z "${DISPLAY:-}" ]; then
  eval "$(systemctl --user show-environment 2>/dev/null | grep -E '^(DISPLAY|XAUTHORITY)=' | sed 's/^/export /')"
fi
[ -n "${DISPLAY:-}" ] || { echo "no desktop display (log in on the desktop): KeiView would render in software"; exit 1; }
echo "KeiView display: DISPLAY=$DISPLAY XAUTHORITY=${XAUTHORITY:-}"
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times_gpu.tsv KEI_ROUND=r22
M22=runs/keipilot_mc22p/last.pt         # round 21's result (the init of mc23p, the KeiView DAgger's driver)
[ -f $M22 ] && sha256sum -c runs/keipilot_mc22p/DONE || { echo "no $M22 (round 21)"; exit 1; }
SETS=${SETS:-"mc_r22_gw_osm_expert mc_r22_gw_osm_dagger_mc22p mc_r22_gw_un_dagger_mc22p mc_r22_cw_dagger_mc22p"}
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
GPU="tools/twopc/gpu_run.sh --log logs/twopc/gpu_jobs.log --"
mkdir -p logs/twopc runs/twopc runs/eval/steplog runs/steps/gpu

# ---- 0. KeiView sets (round22.sh's recipes, the wait point 2 m back)
KV_CW=${KV_CW:-6000} KV_CWL=${KV_CWL:-4000} KV_GW=${KV_GW:-4000}
B="--rig wide_narrow --renderer keiview --episodes_per_town 3 --workers 3 --expert_wait_back 2"
CW="--hidden_cars 1 --crosswalks 0.7 --crosswalk_spawn 1.5 --focus_crosswalk 8 --focus_yield 0.15"
CW="$CW --focus_reasons red_light crosswalk pedestrian yield junction_blocked --npc_past_line 2"
PR="--hidden_cars 1 --focus_yield 0.3 --focus_priority 40 --focus_reasons yield crossing stop_sign junction_blocked"
BJ="--town_style bigjunction --jam_fixes 1 --via_right 0.8"
TP="--town_style twophase --jam_fixes 1"
OSM="--osm_towns osm_sapporo_n osm_sapporo_e osm_sapporo_s --jam_fixes 1 --ego_patience 3"
G="--mode dagger --ckpt $M22 --device cuda --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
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
  col mc_r22_cw_kv_dagger_mc22p $KV_CW $BJ $CW $G --seed 4711 || return 1
  col mc_r22_cwl_kv_dagger_mc22p $KV_CWL $TP $CW $G --seed 4712 || return 1
  col mc_r22_gw_kv_dagger_mc22p $KV_GW $OSM $PR $G --seed 4713
}
stage collect_kv collect_kv || exit 1
echo R22_KV_COLLECT_DONE

# ---- 1. mc23p
wait_data() {
  local n
  for n in $SETS; do
    until [ -f data/$n/.done ]; do sleep "$KEI_POLL"; done
    [ "$(cat data/$n/.done)" = "$(git rev-parse HEAD)" ] \
        || { echo "data/$n was collected at $(cat data/$n/.done), this is $(git rev-parse HEAD)"; return 1; }
  done
}
[ -f runs/keipilot_mc23p/DONE ] || stage wait_data wait_data || exit 1
echo R22_DATA_THERE
arg() { uv run python -c "import torch; print(' '.join(torch.load('$M22', map_location='cpu')['args']['$1']))"; }
train() {
  local D W n T
  D=$(arg data) && W=$(arg dir_weight) || return 1
  for n in $SETS $KV_SETS; do D="$D data/$n"; W="$W data/$n=2"; done
  ls -d $D >/dev/null || return 1
  T="--bs 48 --speed_input --speed_drop 0.5 --cf_prob 0.5 --cf_weight 1.5 --mem_input --aux_weight 0.5 --workers 8"
  T="$T --kv_weight 2 --dagger_weight 2 --mmap --tl_visible --give_stop_share 0.08 --give_stop_window 1.5"
  $GPU uv run scripts/train.py --data $D --init $M22 --out runs/keipilot_mc23p --epochs 4 \
      --samples_per_epoch 200000 $T --dir_weight $W && mark_run runs/keipilot_mc23p
}
[ -f runs/keipilot_mc23p/DONE ] || stage train train || exit 1
echo R22_TRAIN_DONE

# ---- 2. KeiView suites and curve courses
kv() {   # kv TAG CKPT: round 21's KeiView suites, long3c left to the Mac; hidden_right and crosswalks with step logs
  local TAG=$1 E="$GPU uv run scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview --workers 3" s e f sl
  local o=runs/eval/$TAG
  for s in unsig_kv unsig_sub_kv; do [ -f ${o}_${s}_keiview.json ] || $E --suite $s --out ${o}_${s}_keiview.json || return 1; done
  for s in parked bigjunction hidden_right arrows crosswalks ramp_routes suburban; do
    sl=""; case $s in hidden_right|crosswalks) sl="--step_log runs/steps/gpu/${TAG}_${s}_keiview";; esac
    [ -f ${o}_${s}_keiview.json ] || $E --suite $s $sl --out ${o}_${s}_keiview.json || return 1
  done
  [ -f ${o}_long3c_dense_keiview.json ] || $E --suite long3c --dense --out ${o}_long3c_dense_keiview.json || return 1
  for e in 100 200 300; do
    f=runs/eval/osm_sapporo/${TAG}$([ $e = 100 ] || echo _ep$e)_keiview_pat3
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 --out $f.json || return 1
  done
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
stage eval_kv kv keipilot_mc23p_$H runs/keipilot_mc23p/last.pt || exit 1
stage curve curve mc23p runs/keipilot_mc23p/last.pt || exit 1
stage base_steplog_kv steplog_kv keipilot_mc22p_$H $M22 || exit 1
echo R22_KV_MC23P_DONE
echo MC_ROUND22_GPU_DONE
