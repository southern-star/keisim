#!/bin/bash
# Two-machine round 30 (mc26p -> mc31p), the Mac mini's half. One question (docs/roadmap.md 2v): round 28's scenes and
# round 27's length together, do their gains add up? No new data. mc31p is mc29p (its 162 sets, weights and settings,
# from mc26p's weights) with 20 epochs instead of 4. Round 29 (the training town) is another round and waits.
#   KEI_REMOTE_DIR=THE_3060_PCS_COPY bash docs/multicam/rounds/round30.sh 2>&1 | tee -a logs/round30.log
# 0. checks: same commit on both machines, the models, the rulers and mc27p's results here; start round30_gpu.sh there
# 1. wait for mc31p (about 4 h 15 min), pull it
# 2. its rulers and 100 KeiSim routes, while the 3060 PC drives its 40 KeiView routes
# 3. the gate: round 28's lines, unchanged, and two more (runs/twopc/gate_r30.txt, .json). The script ends there either
#    way: no full evaluation
# Every step skips what is already there. Markers in the log: R30_CHECKS_DONE, R30_PULL_DONE, R30_GATE_OK or
# R30_GATE_STOP, MC_ROUND30_DONE.
#   WORKERS     evaluate.py's workers (default 10)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--go_as" tools/round28_gate.py && [ -f tools/parked_wait_report.py ] && [ -f bench/run_script.py ] \
    || { echo "not the code of round 30"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r30 KEI_DEVICE=mps
W=${WORKERS:-10}
M31=runs/keipilot_mc31p/last.pt
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
E27=runs/eval/mac/keipilot_mc27p_$H E31=runs/eval/mac/keipilot_mc31p_$H
G=runs/eval/gpu                          # the 3060 PC's KeiView results
R=runs/twopc/ruler_r27                   # round 27's frozen list of sets and one JSON per model
LAB=runs/twopc/wait_r28_label.json WAIT=runs/twopc/wait_r30.json
CW="crosswalks crosswalks_sw12 bigjunction"
mkdir -p runs/twopc $G logs

# ---- 0. checks
same_code || exit 1
for m in mc26p mc27p mc28p mc29p; do sha256_check runs/keipilot_$m/DONE || { echo "no keipilot_$m here"; exit 1; }; done
for s in parked parked_600m $CW; do [ -f ${E27}_$s.json ] || { echo "no ${E27}_$s.json (round26.sh)"; exit 1; }; done
for s in parked parked_600m; do
  [ -f $G/keipilot_mc27p_${H}_${s}_keiview.json ] || { echo "no KeiView result of mc27p, $s (round26.sh)"; exit 1; }
done
for f in $R/sets.json $R/keipilot_mc27p.json $LAB; do [ -s $f ] || { echo "no $f (round27.sh, round28.sh)"; exit 1; }; done
# the ruler of the waits counts: decided in round 28, before mc29p was there
grep -q '"gate": "ok"' runs/twopc/follows_r28.json || { echo "no follows_r28.json that lets the ruler count"; exit 1; }
remote_bg round30_gpu "bash docs/multicam/rounds/round30_gpu.sh" || exit 1
echo R30_CHECKS_DONE

# ---- 1. mc31p
[ -f runs/keipilot_mc31p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc31p/DONE round30_gpu || exit 1
[ -f $M31 ] && sha256_check runs/keipilot_mc31p/DONE || stage pull pull_run runs/keipilot_mc31p || exit 1
echo R30_PULL_DONE

# ---- 2. rulers and routes
rulers() {
  local m c=""
  for m in mc27p mc28p mc29p mc31p; do c="$c runs/keipilot_$m/last.pt"; done
  uv run python tools/parked_wait_report.py read --label $LAB --json $WAIT --base keipilot_mc27p --ckpt $c \
      > runs/twopc/wait_r30.txt || { cat runs/twopc/wait_r30.txt; return 1; }
  cat runs/twopc/wait_r30.txt
  uv run python tools/ruler_report.py read --sets $R/sets.json --dir $R --ckpt $M31 || return 1
  uv run python tools/ruler_report.py table --dir $R --models keipilot_mc27p keipilot_mc28p keipilot_mc29p keipilot_mc31p \
      --diff keipilot_mc27p:keipilot_mc31p > runs/twopc/ruler_r30.txt || return 1
  cat runs/twopc/ruler_r30.txt
}
stage rulers rulers || exit 1
routes() {
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $M31 $L --workers $W" s
  local SW="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"      # as round26.sh
  [ -f ${E31}_parked_600m.json ] || $E --suite parked --route_length 600 --max_steps 4000 --out ${E31}_parked_600m.json || return 1
  for s in parked crosswalks bigjunction; do [ -f ${E31}_$s.json ] || $E --suite $s --out ${E31}_$s.json || return 1; done
  [ -f ${E31}_crosswalks_sw12.json ] || $E --suite crosswalks $SW --out ${E31}_crosswalks_sw12.json
}
stage routes routes || exit 1
pull_kv() {   # its two KeiView results, once the 3060 PC has both
  local s
  for s in parked parked_600m; do
    [ -f $G/keipilot_mc31p_${H}_${s}_keiview.json ] && continue
    wait_remote_file runs/eval/keipilot_mc31p_${H}_${s}_keiview.json round30_gpu || return 1
    rsync -a "$(rpath runs/eval/keipilot_mc31p_${H}_${s}_keiview.json)" $G/ || return 1
  done
}
stage wait_kv31 pull_kv || exit 1
stage wait_gpu remote_wait round30_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1

# ---- 3. the gate
kv() { printf "$G/keipilot_$1_${H}_%s_keiview.json " parked parked_600m; }
uv run python tools/round28_gate.py gate --kv_base $(kv mc27p) --kv_new $(kv mc31p) \
    --sim_base ${E27}_parked.json ${E27}_parked_600m.json --sim_new ${E31}_parked.json ${E31}_parked_600m.json \
    --cw_base $(printf "${E27}_%s.json " $CW) --cw_new $(printf "${E31}_%s.json " $CW) \
    --dir $R --wait $WAIT --follows runs/twopc/follows_r28.json --names keipilot_mc27p keipilot_mc31p \
    --go_as keipilot_mc28p --ped_max 1 \
    --json runs/twopc/gate_r30.json > runs/twopc/gate_r30.txt || { cat runs/twopc/gate_r30.txt; exit 1; }
cat runs/twopc/gate_r30.txt
case "$(tail -1 runs/twopc/gate_r30.txt)" in
  "gate: ok "*) echo R30_GATE_OK;;
  "gate: stop "*) echo R30_GATE_STOP;;
  *) echo "no reading of runs/twopc/gate_r30.txt"; exit 1;;
esac
echo MC_ROUND30_DONE
