#!/bin/bash
# Two-machine round 32 (mcavg3p -> mc33p), the Mac mini's half. One question (docs/roadmap.md 2aa): does many times more of
# the model's own driving into turns with people past them end its crosswalk violations there? Short scenes: from before a
# turn at a signal to 8 m past the zebra at its exit (collect.py --turn_end, evaluate.py --suite turns).
#   KEI_REMOTE_DIR=THE_3060_PCS_COPY bash docs/multicam/rounds/round32.sh 2>&1 | tee -a logs/round32.log
# 0. checks: same commit on both machines, mcavg3p and mc22p, mcavg3p's 277 routes and rulers of roadmap 2y
# 1. the ruler: mcavg3p drives 2000 scenes in towns no training uses; too few violations to compare: 2000 more; still too
#    few: the round ends here, nothing collected
# 2. round32_gpu.sh on the 3060 PC collects KeiView scenes; the KeiSim ones here; enough of them (tools/round32_gate.py
#    material), then over to the 3060 PC, which trains mc33p, 4 x 200k. Meanwhile mc22p on the ruler, for the record
# 3. mc33p on the ruler (gate "turns"); only if met: round 27's rulers and the 277 routes (gate "keep"). No full evaluation
# Every step skips what is already there. Markers in the log: R32_CHECKS_DONE, R32_SCENES_OK or R32_SCENES_STOP,
# R32_COLLECT_DONE, R32_MATERIAL_OK or R32_MATERIAL_STOP, R32_PULL_DONE, R32_TURNS_OK, R32_GATE_OK or R32_GATE_STOP,
# MC_ROUND32_DONE.
#   WORKERS     evaluate.py's workers (default 10)
#   FRAMES      frames of each of the two sets (default 60000: about 2,700 scenes each, both together about 3 h 40 min)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--turn_end" scripts/collect.py && [ -f tools/round32_gate.py ] && [ -f bench/run_script.py ] \
    || { echo "not the code of round 32"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r32 KEI_DEVICE=mps
W=${WORKERS:-10}
B=mcavg3p N=mc33p
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
R=runs/twopc/ruler_r27                   # round 27's frozen list of sets and one JSON per model
E=runs/eval/mac
SETS="mc_r32_ts_tp_dagger_mcavg3p mc_r32_ts_bj_dagger_mcavg3p"
ROUTES="parked parked_600m hidden_right arrows bigjunction unsig suburban ramps unsig_sub crosswalks crosswalks_sub_bk8"  # 277
GATE="uv run python tools/round32_gate.py"
STOPPED=runs/twopc/r32_stopped           # on the 3060 PC: the round ended before the training, do not wait for the sets
mkdir -p runs/twopc $E logs

# ---- 0. checks
same_code || exit 1
for m in $B mc22p; do sha256_check runs/keipilot_$m/DONE || { echo "no keipilot_$m here"; exit 1; }; done
for s in $ROUTES; do [ -s $E/keipilot_${B}_${H}_$s.json ] || { echo "no result of $B on $s (roadmap 2y)"; exit 1; }; done
[ -s $R/keipilot_$B.json ] && [ -s $R/sets.json ] || { echo "no $R/keipilot_$B.json"; exit 1; }
echo R32_CHECKS_DONE

files() { local m=$1 s; shift; for s in "$@"; do echo $E/keipilot_${m}_${H}_$s.json; done; }     # files MODEL SUITES...
drive() {   # drive MODEL SUITES...: the suites it has not driven yet
  local m=$1 s x f; shift
  for s in "$@"; do
    f=$(files $m $s)
    [ -s $f ] && continue
    x="--suite $s"; [ $s = parked_600m ] && x="--suite parked --route_length 600 --max_steps 4000"
    uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt runs/keipilot_$m/last.pt $L --workers $W $x \
        --step_log runs/steps/mac/keipilot_${m}_${H}_$s --out $f || return 1
  done
}
judge() {   # judge NAME WHAT ARGS...: one decision; 0 ok, 1 stop, ends the script where there is no reading
  local o=runs/twopc/gate_r32_$1 w=$2; shift 2
  $GATE $w "$@" --json $o.json > $o.txt || { cat $o.txt; echo "no reading of $o.txt"; exit 1; }
  cat $o.txt
  case "$(tail -1 $o.txt)" in "gate: ok "*) return 0;; "gate: stop "*) return 1;; esac
  echo "no reading of $o.txt"; exit 1
}

# ---- 1. the ruler, before anything is collected
T="turns turns_bj"
stage turns_base drive $B $T || exit 1
if ! judge scenes scenes --res $(files $B $T); then
  T="$T turns2 turns2_bj"
  stage turns_base2 drive $B $T || exit 1
  judge scenes2 scenes --res $(files $B $T) || { echo R32_SCENES_STOP; echo MC_ROUND32_DONE; exit 0; }
fi
echo R32_SCENES_OK

# ---- 2. the scenes: mcavg3p drives all the time, the expert only labels (and takes a frozen car on)
TS="--rig wide_narrow --expert_wait_back 2 --jam_fixes 1 --hidden_cars 1 --crosswalks 0.7 --crosswalk_spawn 2.5"
TS="$TS --via_signal 1 --via_signal_left 0.5 --turn_end 8 --route_min 200 --route_max 200 --focus_yield 0.05"
TS="$TS --focus_reasons crosswalk pedestrian --people_plain_keep 0.1"
G="--mode dagger --ckpt runs/keipilot_$B/last.pt --device mps --beta_rate 0 --freeze_takeover 4"
G="$G --freeze_reasons curve cruise crossing"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py "$@" --out data/$n > logs/$n.log 2>&1 || { tail -30 logs/$n.log; return 1; }
  git rev-parse HEAD > data/$n/.done
}
collect() {
  local a b ra rb
  col mc_r32_ts_tp_dagger_mcavg3p $TS $G --town_style twophase --frames ${FRAMES:-60000} --workers 5 --seed 5601 & a=$!
  col mc_r32_ts_bj_dagger_mcavg3p $TS $G --town_style bigjunction --frames ${FRAMES:-60000} --workers 5 --seed 5602 & b=$!
  wait $a; ra=$?
  wait $b; rb=$?
  [ $ra = 0 ] && [ $rb = 0 ]
}
if [ ! -f runs/keipilot_$N/DONE ]; then
  rsh "mkdir -p runs/twopc; rm -f $STOPPED" || exit 1
  remote_bg round32_gpu "bash docs/multicam/rounds/round32_gpu.sh" || exit 1
fi
stage collect collect || exit 1
for n in $SETS; do echo "== $n"; grep "^people past a turn\|turns driven" logs/$n.log; done | tee runs/twopc/scenes_r32.txt
echo R32_COLLECT_DONE
judge material material --sets $(printf "data/%s " $SETS) \
    || { rsh "touch $STOPPED"; echo R32_MATERIAL_STOP; echo MC_ROUND32_DONE; exit 0; }
echo R32_MATERIAL_OK
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
[ -f runs/keipilot_$N/DONE ] || stage push push || exit 1
stage turns_mc22p drive mc22p $T || exit 1

# ---- 3. mc33p
[ -f runs/keipilot_$N/DONE ] || stage wait_train wait_remote_file runs/keipilot_$N/DONE round32_gpu || exit 1
[ -f runs/keipilot_$N/last.pt ] && sha256_check runs/keipilot_$N/DONE || stage pull pull_run runs/keipilot_$N || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
echo R32_PULL_DONE
stop() { echo "stopped at $1"; echo R32_GATE_STOP; echo MC_ROUND32_DONE; exit 0; }
stage turns_new drive $N $T || exit 1
judge turns turns --base $(files $B $T) --new $(files $N $T) || stop turns
echo R32_TURNS_OK
stage rulers uv run python tools/ruler_report.py read --sets $R/sets.json --dir $R --ckpt runs/keipilot_$N/last.pt || exit 1
stage routes drive $N $ROUTES || exit 1
judge keep keep --base $(files $B $ROUTES) --new $(files $N $ROUTES) --rulers $R --names keipilot_$B keipilot_$N || stop keep
echo R32_GATE_OK
echo MC_ROUND32_DONE
