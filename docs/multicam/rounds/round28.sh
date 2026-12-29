#!/bin/bash
# Two-machine round 28 (mc26p -> mc29p), the Mac mini's half. One question (docs/roadmap.md 2u): do scenes of waiting
# behind parked cars right after the car ahead has passed them end KeiView's routes where the ego and the oncoming car
# wait for each other for good? What changes, in the data only: 50k KeiSim frames (collect.py --parked_wait_reach,
# --parked_wait_keep, --parked_late). mc29p starts from mc26p like mc27p and trains on mc27p's sets + these.
#   KEI_REMOTE_DIR=THE_3060_PCS_COPY bash docs/multicam/rounds/round28.sh 2>&1 | tee -a logs/round28.log
# 0. checks: same commit on both machines, the models, the frozen rulers and mc27p's results here; start
#    round28_gpu.sh there: mc28p on KeiView's 40 parked routes while this machine collects
# 1. data (Mac): the expert 40k, mc27p's DAgger 10k. The scenes of each set: runs/twopc/scenes_r28.txt
# 2. push the sets; the 3060 PC trains mc29p, 4 x 200k. Meanwhile the ruler of the waits (tools/parked_wait_report.py)
#    on the models there are
# 3. mc28p's KeiView routes: does that ruler follow the driving (round28_gate.py follows)? Decided before mc29p is here
# 4. pull mc29p; its rulers; 100 KeiSim routes; its 40 KeiView routes (the 3060 PC); the gate (runs/twopc/gate_r28.txt,
#    .json). The script ends there either way: no full evaluation
# Every step skips what is already there. Markers in the log: R28_CHECKS_DONE, R28_COLLECT_DONE, R28_PUSH_DONE,
# R28_KNOWN_DONE, R28_RULER_COUNTS or R28_RULER_RECORD_ONLY, R28_PULL_DONE, R28_GATE_OK or R28_GATE_STOP, MC_ROUND28_DONE.
#   WORKERS     evaluate.py's workers (default 10)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--parked_late" scripts/collect.py && [ -f tools/parked_wait_report.py ] && [ -f tools/round28_gate.py ] \
    && [ -f bench/run_script.py ] || { echo "not the code of round 28"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r28 KEI_DEVICE=mps
W=${WORKERS:-10}
M27=runs/keipilot_mc27p/last.pt         # the DAgger's driver, the base of the gate
M29=runs/keipilot_mc29p/last.pt
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
E27=runs/eval/mac/keipilot_mc27p_$H E29=runs/eval/mac/keipilot_mc29p_$H
G=runs/eval/gpu                          # the 3060 PC's KeiView results
R=runs/twopc/ruler_r27                   # round 27's frozen list of sets and one JSON per model
LAB=runs/twopc/wait_r28_label.json WAIT=runs/twopc/wait_r28.json
CW="crosswalks crosswalks_sw12 bigjunction"
mkdir -p runs/twopc $G logs

# ---- 0. checks
same_code || exit 1
for m in mc22p mc26p mc27p mc28p; do sha256_check runs/keipilot_$m/DONE || { echo "no keipilot_$m here"; exit 1; }; done
for s in parked parked_600m $CW; do [ -f ${E27}_$s.json ] || { echo "no ${E27}_$s.json (round26.sh)"; exit 1; }; done
for s in parked parked_600m; do
  [ -f $G/keipilot_mc27p_${H}_${s}_keiview.json ] || { echo "no KeiView result of mc27p, $s (round26.sh)"; exit 1; }
done
for f in $R/sets.json $R/keipilot_mc27p.json; do [ -s $f ] || { echo "no $f"; exit 1; }; done
# why the expert waits in the frozen frames: their drives again without pictures; stops if they are not the same
[ -s $LAB ] || stage label uv run python tools/parked_wait_report.py label --sets $R/sets.json --json $LAB || exit 1
remote_bg round28_gpu "bash docs/multicam/rounds/round28_gpu.sh" || exit 1
echo R28_CHECKS_DONE

# ---- 1. data (the set names are also round28_gpu.sh's SETS)
RT="--town_style roadtypes"
TP="--town_style twophase"
PK="--rig wide_narrow --expert_wait_back 2 --hidden_cars 1 --jam_fixes 1 --parked 8 --dart_out 0.6 --near_route 80"
PK="$PK --vehicle_spacing 22 45 --focus_yield 0.05 --focus_parked 30 --focus_reasons yield junction_blocked parked"
PK="$PK --parked_plain_keep 0.15 --stand_parked 0.2 --stand_hold 0.6 2.5"
PK="$PK --parked_wait_reach 22 --parked_wait_keep 0.1"
LATE="--parked_late 0.7"
D="--mode dagger --ckpt $M27 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
SETS="mc_r28_pk_rt_expert mc_r28_pk_tp_expert mc_r28_pk_rt_dagger_mc27p mc_r28_pk_tp_dagger_mc27p"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py "$@" --out data/$n > logs/$n.log 2>&1 || { tail -30 logs/$n.log; return 1; }
  git rev-parse HEAD > data/$n/.done
}
both() {   # both PID PID: wait for the two, fail if one failed
  local ra rb
  wait $1; ra=$?
  wait $2; rb=$?
  [ $ra = 0 ] && [ $rb = 0 ]
}
collect() {
  local a
  col mc_r28_pk_rt_expert $RT $PK $LATE --frames 24000 --workers 6 --seed 5801 & a=$!
  col mc_r28_pk_tp_expert $TP $PK $LATE --frames 16000 --workers 4 --seed 5802 &
  both $a $! || return 1
  col mc_r28_pk_rt_dagger_mc27p $RT $PK $D --frames 5000 --workers 5 --seed 5803 & a=$!
  col mc_r28_pk_tp_dagger_mc27p $TP $PK $D --frames 5000 --workers 5 --seed 5804 &
  both $a $!
}
missing() { local n; for n in $SETS; do [ -f data/$n/.done ] || return 0; done; return 1; }
if missing; then stage collect collect || exit 1; fi
for n in $SETS; do echo "== $n"; grep -A 2 "^parked cars" logs/$n.log; done | tee runs/twopc/scenes_r28.txt
echo R28_COLLECT_DONE

# ---- 2. to the 3060 PC; the ruler of the waits on the models there are
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R28_PUSH_DONE
waits() {   # waits MODEL...: the ruler of the waits
  local m c=""
  for m in "$@"; do c="$c runs/keipilot_$m/last.pt"; done
  uv run python tools/parked_wait_report.py read --label $LAB --json $WAIT --base keipilot_mc27p --ckpt $c
}
stage read_known waits mc22p mc26p mc27p mc28p || exit 1
echo R28_KNOWN_DONE

# ---- 3. does it follow the driving? mc28p's KeiView routes, before mc29p is here
kv() { printf "$G/keipilot_$1_${H}_%s_keiview.json " parked parked_600m; }
pull_kv() {   # pull_kv MODEL: its two KeiView results, once the 3060 PC has both
  local s
  for s in parked parked_600m; do
    [ -f $G/keipilot_$1_${H}_${s}_keiview.json ] && continue
    wait_remote_file runs/eval/keipilot_$1_${H}_${s}_keiview.json round28_gpu || return 1
    rsync -a "$(rpath runs/eval/keipilot_$1_${H}_${s}_keiview.json)" $G/ || return 1
  done
}
stage wait_kv28 pull_kv mc28p || exit 1
[ -s runs/twopc/follows_r28.json ] || uv run python tools/round28_gate.py follows --kv_base $(kv mc27p) --kv_new $(kv mc28p) \
    --not_yet $M29 --json runs/twopc/follows_r28.json > runs/twopc/follows_r28.txt \
    || { cat runs/twopc/follows_r28.txt; exit 1; }
cat runs/twopc/follows_r28.txt
case "$(tail -1 runs/twopc/follows_r28.txt)" in
  "gate: ok "*) echo R28_RULER_COUNTS;;
  "gate: stop "*) echo R28_RULER_RECORD_ONLY;;
  *) echo "no reading of runs/twopc/follows_r28.txt"; exit 1;;
esac

# ---- 4. mc29p and the gate
[ -f runs/keipilot_mc29p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc29p/DONE round28_gpu || exit 1
[ -f $M29 ] && sha256_check runs/keipilot_mc29p/DONE || stage pull pull_run runs/keipilot_mc29p || exit 1
echo R28_PULL_DONE
rulers() {
  waits mc27p mc29p > runs/twopc/wait_r28.txt || { cat runs/twopc/wait_r28.txt; return 1; }
  cat runs/twopc/wait_r28.txt
  uv run python tools/ruler_report.py read --sets $R/sets.json --dir $R --ckpt $M29 || return 1
  uv run python tools/ruler_report.py table --dir $R --models keipilot_mc22p keipilot_mc26p keipilot_mc27p keipilot_mc29p \
      --diff keipilot_mc27p:keipilot_mc29p > runs/twopc/ruler_r28.txt || return 1
  cat runs/twopc/ruler_r28.txt
}
stage rulers rulers || exit 1
routes() {
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $M29 $L --workers $W" s
  local SW="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"      # as round26.sh
  [ -f ${E29}_parked_600m.json ] || $E --suite parked --route_length 600 --max_steps 4000 --out ${E29}_parked_600m.json || return 1
  for s in parked crosswalks bigjunction; do [ -f ${E29}_$s.json ] || $E --suite $s --out ${E29}_$s.json || return 1; done
  [ -f ${E29}_crosswalks_sw12.json ] || $E --suite crosswalks $SW --out ${E29}_crosswalks_sw12.json
}
stage routes routes || exit 1
stage wait_kv29 pull_kv mc29p || exit 1
stage wait_gpu remote_wait round28_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
uv run python tools/round28_gate.py gate --kv_base $(kv mc27p) --kv_new $(kv mc29p) \
    --sim_base ${E27}_parked.json ${E27}_parked_600m.json --sim_new ${E29}_parked.json ${E29}_parked_600m.json \
    --cw_base $(printf "${E27}_%s.json " $CW) --cw_new $(printf "${E29}_%s.json " $CW) \
    --dir $R --wait $WAIT --follows runs/twopc/follows_r28.json --names keipilot_mc27p keipilot_mc29p \
    --json runs/twopc/gate_r28.json > runs/twopc/gate_r28.txt || { cat runs/twopc/gate_r28.txt; exit 1; }
cat runs/twopc/gate_r28.txt
case "$(tail -1 runs/twopc/gate_r28.txt)" in
  "gate: ok "*) echo R28_GATE_OK;;
  "gate: stop "*) echo R28_GATE_STOP;;
  *) echo "no reading of runs/twopc/gate_r28.txt"; exit 1;;
esac
echo MC_ROUND28_DONE
