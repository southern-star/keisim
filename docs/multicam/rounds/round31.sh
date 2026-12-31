#!/bin/bash
# Two-machine round 31 (mc30p -> mc32p), the Mac mini's half. One question (docs/red_stop_round.md): when red no longer
# teaches "go on" for want of braking room, does a model that reads the red light stop before the junction? The labels
# change (train.py --red_rule entry), and the training town's share goes from 20 to 10 %; nothing is collected.
#   KEI_REMOTE_DIR=THE_3060_PCS_COPY bash docs/multicam/rounds/round31.sh 2>&1 | tee -a logs/round31.log
# 0. checks: same commit on both machines, mc22p's and mc30p's weights, rulers and drives of round 29, Chrome
# 1. round31_gpu.sh trains mc32p on the 3060 PC, 4 x 200k. Meanwhile mc30p's approaches to the lights here
#    (web/next/tools/stop.mjs) and mc22p's and mc30p's drives in the training town, whose parked cars were missing in
#    round 29 (#187); both skipped when they are there and neither the app nor the tools have changed since. The pictures
#    of round 29, without those cars, stay: material and ruler are the same for mc30p and mc32p
# 2. pull mc32p; the gate (tools/round31_gate.py), in this order, the round ends at the first stop: A stop, B keep,
#    C towns, D routes. No full evaluation and no release here
# Every step skips what is already there. Markers in the log: R31_CHECKS_DONE, R31_BASE_DONE, R31_PULL_DONE,
# R31_A_OK ... R31_D_OK, R31_GATE_OK or R31_GATE_STOP, MC_ROUND31_DONE.
#   WORKERS     evaluate.py's workers (default 10)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--red_rule" scripts/train.py && [ -f tools/round31_gate.py ] && [ -f web/next/tools/stop.mjs ] \
    && [ -f bench/run_script.py ] || { echo "not the code of round 31"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r31 KEI_DEVICE=mps
W=${WORKERS:-10}
TOP=$PWD
M22=runs/keipilot_mc22p/last.pt M30=runs/keipilot_mc30p/last.pt M32=runs/keipilot_mc32p/last.pt
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
R=runs/twopc/ruler_r27                   # round 27's frozen list of sets and one JSON per model
N=runs/twopc/next_r29                    # what the models read in ho_training_town
O=runs/eval/mac/r29                      # round 29's drives of mc22p and mc30p
D=runs/eval/mac/r31                      # stop_MODEL.json, towns_MODEL.json, training_MODEL.json, keipilot_MODEL_SUITE.json
CW="crosswalks crosswalks_sw12 bigjunction"
GATE="uv run python tools/round31_gate.py"
mkdir -p runs/twopc $D logs

# ---- 0. checks
same_code || exit 1
for m in mc22p mc30p; do sha256_check runs/keipilot_$m/DONE || { echo "no keipilot_$m here"; exit 1; }; done
for f in data/ho_training_town/.done $R/sets.json $R/keipilot_mc22p.json $N/keipilot_mc22p.json $N/keipilot_mc30p.json \
    $O/towns_{mc22p,mc30p}.json $O/keipilot_mc22p_{parked,parked_600m,crosswalks,crosswalks_sw12,bigjunction}.json \
    web/models/keipilot_{mc,mc30p}.onnx; do [ -s $f ] || { echo "no $f (round29.sh)"; exit 1; }; done
sha256_check runs/twopc/mc22p_onnx.sha256 || { echo "web/models/keipilot_mc.onnx is not v0.15.0's (mc22p)"; exit 1; }
[ -d web/node_modules/onnxruntime-web ] && [ -d web/node_modules/puppeteer-core ] && [ -d web/node_modules/three ] \
    || { echo "web/node_modules is not complete (web/README.md: npm install, onnxruntime-web)"; exit 1; }
[ -x "${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}" ] || { echo "no Chrome"; exit 1; }
# earlier drives count only if what they ran on is what mc32p will run on: since FILE.commit PATHS...
# (since round 29's drives in the real towns: web/next/tools/stop.mjs is new, and the training town has its parked cars
# back; keipilot/data.py only makes the labels of the training)
since() {
  local f=$1; shift
  git diff --quiet "$(cat $f.commit)" HEAD -- "$@" || { echo "$f: made at $(cat $f.commit), $* changed since"; return 1; }
}
since $O/towns_mc22p web ':!web/next/tools/stop.mjs' ':!web/next/src/world/training' || exit 1
since $O/keipilot_mc22p keisim keipilot ':!keipilot/data.py' scripts/evaluate.py bench/run_script.py || exit 1
echo R31_CHECKS_DONE

# ---- 1. the training on the 3060 PC; mc30p's approaches to the lights meanwhile
remote_bg round31_gpu "bash docs/multicam/rounds/round31_gpu.sh" || exit 1
approach() {   # approach MODEL: every light, both pictures, all three ways; about 13 min
  local o=$D/stop_$1
  [ -f $o.json ] && { since $o web; return; }
  (cd web/next && node tools/stop.mjs --model ../models/keipilot_$1.onnx --out $TOP/$o.part) || return 1
  git rev-parse HEAD > $o.commit && mv $o.part $o.json
}
stage base_stop approach mc30p || exit 1
drive() {   # drive TOOL OUT ARGS...: gaps.mjs or training.mjs into OUT once; what failed is tried a second time
  local t=$1 o=$2 bad; shift 2
  [ -f $o ] && return
  (cd web/next && node tools/$t.mjs "$@" --out $TOP/$o.part) || return 1
  bad=$(uv run python tools/round29_gate.py mend --file $o.part) || return 1
  if [ -n "$bad" ]; then
    (cd web/next && node tools/$t.mjs $bad "$@" --out $TOP/$o.again) || return 1
    bad=$(uv run python tools/round29_gate.py mend --file $o.part --again $o.again) || return 1
  fi
  [ -z "$bad" ] || { echo "$o: drives failed twice: $bad"; return 1; }
  mv $o.part $o
}
town() {   # town MODEL ONNX: the training town, 4 quarters x 4 towns, both pictures; about 6 min
  local o=$D/training_$1
  [ -f $o.json ] && { since $o web; return; }
  git rev-parse HEAD > $o.commit
  drive training $o.json --seeds 1,2,3,4 --same all,none --at 4 --model ../models/$2.onnx
}
stage base_town22 town mc22p keipilot_mc || exit 1
stage base_town30 town mc30p keipilot_mc30p || exit 1
echo R31_BASE_DONE

# ---- 2. mc32p and the gate
[ -f runs/keipilot_mc32p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc32p/DONE round31_gpu || exit 1
[ -f $M32 ] && sha256_check runs/keipilot_mc32p/DONE || stage pull pull_run runs/keipilot_mc32p || exit 1
stage wait_gpu remote_wait round31_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
echo R31_PULL_DONE
gate() {   # gate LETTER WHAT ARGS...: one part of the gate; ends the round at a stop
  local l=$1 w=$2 o=runs/twopc/gate_r31_$1; shift 2
  $GATE $w "$@" --json $o.json > $o.txt || { cat $o.txt; exit 1; }
  cat $o.txt
  case "$(tail -1 $o.txt)" in
    "gate: ok "*) echo R31_${l}_OK;;
    "gate: stop "*) echo "stopped at $l ($w)"; echo R31_GATE_STOP; echo MC_ROUND31_DONE; exit 0;;
    *) echo "no reading of $o.txt"; exit 1;;
  esac
}
[ -s web/models/keipilot_mc32p.onnx ] || uv run --with onnx --with onnxruntime scripts/export_onnx.py $M32 web/models/keipilot_mc32p.onnx || exit 1
stage stop approach mc32p || exit 1
(cd web/next && node tools/stop.mjs none --with $TOP/$D/stop_mc30p.json; node tools/stop.mjs none --with $TOP/$D/stop_mc32p.json) \
    > runs/twopc/stop_r31.txt
gate A stop --base $D/stop_mc30p.json --new $D/stop_mc32p.json
stage read uv run python tools/next_read_report.py --data data/ho_training_town --dir $N --ckpt $M22 $M30 $M32 || exit 1
stage rulers uv run python tools/ruler_report.py read --sets $R/sets.json --dir $R --ckpt $M32 || exit 1
uv run python tools/ruler_report.py table --dir $R --models keipilot_mc22p keipilot_mc30p keipilot_mc32p --diff keipilot_mc22p:keipilot_mc32p \
    > runs/twopc/ruler_r31.txt || exit 1
cat runs/twopc/ruler_r31.txt
gate B keep --read $N --rulers $R --names keipilot_mc22p keipilot_mc30p keipilot_mc32p
towns() {   # towns MODEL: the real towns, as round29.sh, then the training town; about 45 min
  drive gaps $D/towns_$1.json --only same --runs 3 --at 4 --model ../models/keipilot_$1.onnx && town $1 keipilot_$1
}
stage towns towns mc32p || exit 1
(cd web/next && for f in $O/towns_mc22p $O/towns_mc30p $D/towns_mc32p; do node tools/gaps.mjs none --with $TOP/$f.json; done) > runs/twopc/towns_r31.txt
gate C towns --base $O/towns_mc22p.json --mid $O/towns_mc30p.json --new $D/towns_mc32p.json \
    --town_base $D/training_mc22p.json --town_mid $D/training_mc30p.json --town_new $D/training_mc32p.json
routes() {   # routes MODEL: KeiSim's 100 routes, as round29.sh; about 1 h 10 min
  local P=$D/keipilot_$1 s
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt runs/keipilot_$1/last.pt $L --workers $W"
  local SW="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"
  [ -f ${P}_parked_600m.json ] || $E --suite parked --route_length 600 --max_steps 4000 --out ${P}_parked_600m.json || return 1
  for s in parked crosswalks bigjunction; do [ -f ${P}_$s.json ] || $E --suite $s --out ${P}_$s.json || return 1; done
  [ -f ${P}_crosswalks_sw12.json ] || $E --suite crosswalks $SW --out ${P}_crosswalks_sw12.json
}
stage routes routes mc32p || exit 1
gate D routes --cw_base $(printf "$O/keipilot_mc22p_%s.json " $CW) --cw_new $(printf "$D/keipilot_mc32p_%s.json " $CW) \
    --parked_base $O/keipilot_mc22p_parked.json $O/keipilot_mc22p_parked_600m.json \
    --parked_new $D/keipilot_mc32p_parked.json $D/keipilot_mc32p_parked_600m.json
echo R31_GATE_OK
echo MC_ROUND31_DONE
