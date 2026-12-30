#!/bin/bash
# Two-machine round 29 (mc22p -> mc30p), the Mac mini's half. One question (docs/roadmap.md 2w): does teaching material
# from the training town, as KeiSim Next draws it, let KeiPilot drive the real towns with the very picture people see?
# What changes, in the data only: 120k frames of the training town, a fifth of the samples. The real towns are the test
# and never material. Round 30 came first; it has nothing to do with this one.
#   KEI_REMOTE_DIR=THE_3060_PCS_COPY bash docs/multicam/rounds/round29.sh 2>&1 | tee -a logs/round29.log
# 0. checks: same commit on both machines, mc22p, its rulers, Chrome and the browser's packages
# 1. data (Mac, headless Chrome): ho_training_town, 12k of towns 1-9, only for the ruler, and what mc22p reads there; then
#    training_town, 120k of towns 10-209
# 2. push it; round29_gpu.sh trains mc30p there, 4 x 200k. Meanwhile mc22p's drives here: the real towns, the training
#    town, KeiSim's 100 routes (skipped where they are there and the simulators have not changed since)
# 3. pull mc30p; the gate (tools/round29_gate.py), in this order, the round ends at the first stop: A pictures, B keep,
#    C towns, D routes. No full evaluation and no release here
# Every step skips what is already there. Markers in the log: R29_CHECKS_DONE, R29_COLLECT_DONE, R29_PUSH_DONE,
# R29_BASE_DONE, R29_PULL_DONE, R29_A_OK ... R29_D_OK, R29_GATE_OK or R29_GATE_STOP, MC_ROUND29_DONE.
#   WORKERS     evaluate.py's workers (default 10)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--dir_share" scripts/train.py && grep -q -- "--training_towns" scripts/collect.py && [ -f tools/round29_gate.py ] \
    && [ -f tools/next_read_report.py ] && [ -f bench/run_script.py ] || { echo "not the code of round 29"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r29 KEI_DEVICE=mps
W=${WORKERS:-10}
TOP=$PWD
M22=runs/keipilot_mc22p/last.pt M30=runs/keipilot_mc30p/last.pt
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
R=runs/twopc/ruler_r27                   # round 27's frozen list of sets and one JSON per model
N=runs/twopc/next_r29                    # what the models read in ho_training_town
D=runs/eval/mac/r29                      # the drives: towns_MODEL.json, training_MODEL.json, keipilot_MODEL_SUITE.json
CW="crosswalks crosswalks_sw12 bigjunction"
GATE="uv run python tools/round29_gate.py"
mkdir -p runs/twopc $N $D logs

# ---- 0. checks
same_code || exit 1
sha256_check runs/keipilot_mc22p/DONE || { echo "no keipilot_mc22p here"; exit 1; }
for f in $R/sets.json $R/keipilot_mc22p.json; do [ -s $f ] || { echo "no $f (round27.sh)"; exit 1; }; done
# the page drives with v0.15.0's file where no --model is given: mc22p
echo "2ab1a5a3eb63bb7690155331d09bacfc7b6f7785a46581dd149db3ffac485d03  web/models/keipilot_mc.onnx" > runs/twopc/mc22p_onnx.sha256
sha256_check runs/twopc/mc22p_onnx.sha256 || { echo "web/models/keipilot_mc.onnx is not v0.15.0's"; exit 1; }
[ -d web/node_modules/onnxruntime-web ] && [ -d web/node_modules/puppeteer-core ] && [ -d web/node_modules/three ] \
    || { echo "web/node_modules is not complete (web/README.md: npm install, onnxruntime-web)"; exit 1; }
[ -x "${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}" ] || { echo "no Chrome"; exit 1; }
echo R29_CHECKS_DONE

# ---- 1. data (training_town is also round29_gpu.sh's NEW)
C="--renderer next --rig wide_narrow --episodes_per_town 2 --route_min 150 --route_max 350 --vehicle_spacing 70 160"
C="$C --focus_reasons red_light --stopped_keep 0.4 --expert_wait_back 2 --jam_fixes 1 --hidden_cars 1 --workers 5"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py $C "$@" --out data/$n > logs/$n.log 2>&1 || { tail -30 logs/$n.log; return 1; }
  git rev-parse HEAD > data/$n/.done
}
pictures() { uv run python tools/next_read_report.py --data data/ho_training_town --dir $N --ckpt "$@"; }
stage collect_ho col ho_training_town --training_towns 1 9 --frames 12000 --seed 9001 || exit 1
stage read_base pictures $M22 || exit 1
stage collect col training_town --training_towns 10 209 --frames 120000 --seed 5901 || exit 1
tail -12 logs/training_town.log
echo R29_COLLECT_DONE

# ---- 2. to the 3060 PC; mc22p's drives meanwhile
stage push push_set data/training_town || exit 1
remote_bg round29_gpu "bash docs/multicam/rounds/round29_gpu.sh" || exit 1
echo R29_PUSH_DONE
drive() {   # drive TOOL OUT ARGS...: gaps.mjs or training.mjs into OUT once; what failed is tried a second time
  local t=$1 o=$2 bad; shift 2
  [ -f $o ] && return
  (cd web/next && node tools/$t.mjs "$@" --out $TOP/$o.part) || return 1
  bad=$($GATE mend --file $o.part) || return 1
  if [ -n "$bad" ]; then
    (cd web/next && node tools/$t.mjs $bad "$@" --out $TOP/$o.again) || return 1
    bad=$($GATE mend --file $o.part --again $o.again) || return 1
  fi
  [ -z "$bad" ] || { echo "$o: drives failed twice: $bad"; return 1; }
  mv $o.part $o
}
towns() {   # towns MODEL ARGS...: the real towns, then the training town; about 45 min
  local m=$1; shift
  drive gaps $D/towns_$m.json --only same --runs 3 --at 4 "$@" && drive training $D/training_$m.json --seeds 1,2,3,4 --same all,none --at 4 "$@"
}
routes() {   # routes MODEL: KeiSim's 100 routes, as round26.sh; about 1 h 10 min
  local O=$D/keipilot_$1 s
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt runs/keipilot_$1/last.pt $L --workers $W"
  local SW="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"
  [ -f ${O}_parked_600m.json ] || $E --suite parked --route_length 600 --max_steps 4000 --out ${O}_parked_600m.json || return 1
  for s in parked crosswalks bigjunction; do [ -f ${O}_$s.json ] || $E --suite $s --out ${O}_$s.json || return 1; done
  [ -f ${O}_crosswalks_sw12.json ] || $E --suite crosswalks $SW --out ${O}_crosswalks_sw12.json
}
# mc22p's drives count only if what they ran on is what mc30p will run on: base NAME PATHS... -- COMMAND...
base() {
  local n=$1 p=""; shift
  while [ "$1" != -- ]; do p="$p $1"; shift; done; shift
  if [ -f $D/$n.commit ]; then
    git diff --quiet "$(cat $D/$n.commit)" HEAD -- $p || { echo "$D/$n: driven at $(cat $D/$n.commit), $p changed since"; return 1; }
  else
    git rev-parse HEAD > $D/$n.commit
  fi
  "$@"
}
stage base_towns base towns_mc22p web -- towns mc22p || exit 1
stage base_routes base keipilot_mc22p keisim keipilot scripts/evaluate.py bench/run_script.py -- routes mc22p || exit 1
echo R29_BASE_DONE

# ---- 3. mc30p and the gate
[ -f runs/keipilot_mc30p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc30p/DONE round29_gpu || exit 1
[ -f $M30 ] && sha256_check runs/keipilot_mc30p/DONE || stage pull pull_run runs/keipilot_mc30p || exit 1
stage wait_gpu remote_wait round29_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
echo R29_PULL_DONE
gate() {   # gate LETTER WHAT ARGS...: one part of the gate; ends the round at a stop
  local l=$1 w=$2 o=runs/twopc/gate_r29_$1; shift 2
  $GATE $w "$@" --json $o.json > $o.txt || { cat $o.txt; exit 1; }
  cat $o.txt
  case "$(tail -1 $o.txt)" in
    "gate: ok "*) echo R29_${l}_OK;;
    "gate: stop "*) echo "stopped at $l ($w)"; echo R29_GATE_STOP; echo MC_ROUND29_DONE; exit 0;;
    *) echo "no reading of $o.txt"; exit 1;;
  esac
}
NAMES="--names keipilot_mc22p keipilot_mc30p"
stage read_new pictures $M22 $M30 || exit 1
gate A pictures --dir $N $NAMES
stage rulers uv run python tools/ruler_report.py read --sets $R/sets.json --dir $R --ckpt $M30 || exit 1
uv run python tools/ruler_report.py table --dir $R --models keipilot_mc22p keipilot_mc30p --diff keipilot_mc22p:keipilot_mc30p \
    > runs/twopc/ruler_r29.txt || exit 1
cat runs/twopc/ruler_r29.txt
gate B keep --dir $R $NAMES
[ -s web/models/keipilot_mc30p.onnx ] || uv run --with onnx --with onnxruntime scripts/export_onnx.py $M30 web/models/keipilot_mc30p.onnx || exit 1
stage towns towns mc30p --model ../models/keipilot_mc30p.onnx || exit 1
(cd web/next && node tools/gaps.mjs none --with $TOP/$D/towns_mc22p.json; node tools/gaps.mjs none --with $TOP/$D/towns_mc30p.json) \
    > runs/twopc/towns_r29.txt
gate C towns --base $D/towns_mc22p.json --new $D/towns_mc30p.json --town_base $D/training_mc22p.json --town_new $D/training_mc30p.json
stage routes routes mc30p || exit 1
gate D routes --cw_base $(printf "$D/keipilot_mc22p_%s.json " $CW) --cw_new $(printf "$D/keipilot_mc30p_%s.json " $CW) \
    --parked_base $D/keipilot_mc22p_parked.json $D/keipilot_mc22p_parked_600m.json \
    --parked_new $D/keipilot_mc30p_parked.json $D/keipilot_mc30p_parked_600m.json
echo R29_GATE_OK
echo MC_ROUND29_DONE
