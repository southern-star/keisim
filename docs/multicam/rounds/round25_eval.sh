#!/bin/bash
# Two-machine round 25, the full evaluation of mc26p (parked cars, docs/roadmap.md 2r), the Mac mini's half. round25.sh
# ended at its gate (12-24: 33 of the 40 KeiSim routes with parked cars, mc22p 26). About 14 h on both machines.
# The suites, their options and the reports are round 23's (which never got to them), against mc22p = v0.15.0:
# round 21's results, and the real towns' under label version 9 (runs/eval/mac/label9/).
#   KEI_REMOTE_DIR=workspace/ClaudeDesktop/20261025_MultiCam bash docs/multicam/rounds/round25_eval.sh 2>&1 | tee -a logs/round25_eval.log
# 0. checks: same commit and the same mc26p on both machines, its gate passed, node here (KeiView); start
#    round25_eval_gpu.sh there
# 1. mc22p's baselines, only what is missing
# 2. mc26p: Sapporo, the lateral offset on Nishi-Oi, the KeiSim suites, long3c in KeiView
# 3. wait for the 3060 PC's half, the reports runs/twopc/{times,compare,lat,tl,hold}_r25e.txt
# Every step skips what is already there. Markers in the log: R25E_CHECKS_DONE, R25E_BASELINE_DONE, R25E_MC26P_DONE,
# MC_ROUND25_EVAL_DONE.
#   WORKERS     evaluate.py's workers on this Mac for KeiSim (default 10, bench/BENCHMARK.md); KeiView: 3
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--step_log" scripts/evaluate.py && [ -f bench/run_script.py ] && [ -f tools/lat_offset.py ] \
    && [ -f tools/twopc/compare.py ] && [ -f tools/tl_stand_report.py ] \
    && grep -q "def give_stops" tools/hold_delay_report.py && grep -q "side_left_waits" keisim/config.py \
    || { echo "not the code of round 25"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView suite would stop (brew install node; npm ci in web/)"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r25e KEI_DEVICE=mps
W=${WORKERS:-10}
M22=runs/keipilot_mc22p/last.pt         # v0.15.0
M26=runs/keipilot_mc26p/last.pt
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
STL="hidden_right long3c bigjunction test2"     # the KeiSim suites with step logs (runs/steps/mac/TAG_SUITE)
O9=runs/eval/mac/label9 S9=runs/steps/mac/label9       # the real towns' results under label version 9
mkdir -p runs/twopc $O9/osm_sapporo $O9/lat runs/eval/mac/steplog runs/steps/mac $S9

# ---- 0. checks
same_code || exit 1
for m in keipilot_mc22p keipilot_mc26p; do
  sha256_check runs/$m/DONE || { echo "no $m here"; exit 1; }
  [ "$(cut -d' ' -f1 runs/$m/DONE)" = "$(rsh "sha256sum runs/$m/last.pt" | cut -d' ' -f1)" ] \
      || { echo "$m differs from the 3060 PC's"; exit 1; }
done
grep -q '"gate": "ok"' runs/twopc/gate_r25.json || { echo "mc26p did not pass round25.sh's gate"; exit 1; }
remote_bg round25_eval_gpu "bash docs/multicam/rounds/round25_eval_gpu.sh" || exit 1
echo R25E_CHECKS_DONE

# ---- 1. and 2. evaluation on this Mac
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
SWE="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"
sap() {   # sap TAG CKPT: Sapporo, 300 routes with step logs and 30 long ones with sidewalk bicycles, into label9/
  local TAG=$1 C=$2 e f
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $C $L --workers $W"
  for e in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500; do
    f=$O9/osm_sapporo/${TAG}$([ $e = 100 ] || echo _ep$e)_pat3
    [ -f $f.json ] || $E --osm_town osm_sapporo --routes 20 --episode0 $e --ego_patience 3 \
        --step_log $S9/${TAG}_sapporo --out $f.json || return 1
  done
  f=$O9/osm_sapporo/${TAG}_600m_sw12
  [ -f $f.json ] || $E --osm_town osm_sapporo --routes 30 --route_length 600 --max_steps 4000 $SWE --out $f.json
}
ks() {   # ks TAG CKPT: round 16p's KeiSim suites (parked: the gate's results), into runs/eval/mac/ (the $STL suites with step logs)
  local TAG=$1 C=$2 o=runs/eval/mac/$1 a s
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $C $L --workers $W"
  ev() { local n=$1 sl; shift; case " $STL " in *" $n "*) sl="--step_log runs/steps/mac/${TAG}_$n";; esac
         [ -f ${o}_$n.json ] || $E "$@" $sl --out ${o}_$n.json; }
  ev unsig --suite unsig && ev unsig_sub --suite unsig_sub || return 1
  for s in test long3c; do   # C2: no signal heads drawn
    ev ${s}_signone --suite $s --signal_heads none --step_log runs/steps/mac/${TAG}_${s}_signone || return 1
  done
  for s in crosswalks_bk8 crosswalks_sub_bk8 bigjunction_bk8; do
    ev ${s}x --suite $s --bike_two_stage 1 --bike_overtake 1 --bike_ego_sides 1 || return 1
  done
  for s in crosswalks bigjunction; do ev ${s}_sw12 --suite $s $SWE || return 1; done
  for s in hidden_right hidden_right_sub arrows parked crosswalks crosswalks_sub bigjunction crosswalks_bk8 \
           crosswalks_sub_bk8 bigjunction_bk8 ramp_routes ramps suburban test test2 train long long2; do
    ev $s --suite $s || return 1
  done
  ev parked_600m --suite parked --route_length 600 --max_steps 4000 || return 1
  for a in long3c long3d long3e long3f; do ev $a --suite $a && ev ${a}_dense --suite $a --dense || return 1; done
  for s in ramp_routes suburban long long2; do ev ${s}_dense --suite $s --dense || return 1; done
  ev test_dense --suite test --dense --max_steps 6000 || return 1
}
steplog() {   # steplog TAG CKPT: the $STL suites again with step logs (the baseline's results were run without);
              # their results go to runs/eval/mac/steplog/, not next to the baseline's
  local TAG=$1 s o=runs/eval/mac/steplog/$1
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $2 $L --workers $W"
  for s in $STL; do
    [ -d runs/steps/mac/${TAG}_$s ] || [ -f ${o}_$s.json ] \
        || $E --suite $s --step_log runs/steps/mac/${TAG}_$s --out ${o}_$s.json || return 1
  done
}
kvmac() {   # kvmac TAG CKPT: the KeiView suite moved to this Mac (3 workers, as on the 3060 PC)
  local f=runs/eval/mac/$1_long3c_keiview.json
  [ -f $f ] || uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $2 $L --renderer keiview \
      --workers 3 --suite long3c --out $f
}
lat() {   # lat NAME CKPT: the lateral offset on Nishi-Oi, 60 routes, as the town is and without the residential
          # roads' edge lines (round 16p's), into label9/lat/
  local A="--agent model --ckpt $2 $L --osm_town osm_nishioi --routes 60 --workers $W" o=$O9/lat/$1
  [ -f $o/eval.json ] || uv run python tools/lat_offset.py run $o $A || return 1
  [ -f ${o}_noedge/eval.json ] || uv run python tools/lat_offset.py run ${o}_noedge --res_edge none $A || return 1
  uv run python tools/lat_offset.py report $o ${o}_noedge --json $o.json
}
# mc22p's results and step logs are there: only what is missing is run
stage base_sap sap keipilot_mc22p_$H $M22 || exit 1
stage base_lat lat mc22p $M22 || exit 1
stage base_steplog steplog keipilot_mc22p_$H $M22 || exit 1
stage base_kvmac kvmac keipilot_mc22p_$H $M22 || exit 1
echo R25E_BASELINE_DONE
stage eval_sap sap keipilot_mc26p_$H $M26 || exit 1
stage lat lat mc26p $M26 || exit 1
stage eval_ks ks keipilot_mc26p_$H $M26 || exit 1
stage eval_kvmac kvmac keipilot_mc26p_$H $M26 || exit 1
echo R25E_MC26P_DONE

# ---- 3. the 3060 PC's half, the reports
stage wait_gpu remote_wait round25_eval_gpu || exit 1
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
mkdir -p runs/eval/gpu runs/steps/gpu    # the 3060 PC's results of mc22p and mc26p (KeiView, curves), for the table
rsync -a --prune-empty-dirs --exclude 'mac/' --exclude 'gpu/' --include '*/' --include '*mc22p_*.json' \
    --include '*mc26p_*.json' --exclude '*' "$(rpath runs/eval/)" runs/eval/gpu/ || exit 1
rsync -a "$(rpath runs/steps/gpu/)" runs/steps/gpu/ || exit 1   # its KeiView step logs (hidden_right, crosswalks)
rsync -a runs/eval/mac/ "$(rpath runs/eval/mac/)" || exit 1      # the Mac's results next to the 3060 PC's
uv run python tools/twopc/times_report.py runs/twopc/times.tsv runs/twopc/times_gpu.tsv --round r25e \
    | tee runs/twopc/times_r25e.txt
uv run python tools/twopc/compare.py keipilot_mc22p_$H keipilot_mc26p_$H --dirs runs/eval/mac $O9/osm_sapporo \
    --dirs runs/eval/gpu runs/eval/gpu/label9/osm_sapporo --curve runs/eval/gpu/curve mc22p mc26p \
    | tee runs/twopc/compare_r25e.txt
uv run python tools/lat_offset.py report $O9/lat/mc22p $O9/lat/mc26p $O9/lat/mc22p_noedge $O9/lat/mc26p_noedge \
    --json $O9/lat/mc22p_mc26p.json | tee runs/twopc/lat_r25e.txt
tl() { local s; for s in $STL; do
         uv run python tools/tl_stand_report.py runs/steps/mac/keipilot_mc22p_${H}_$s runs/steps/mac/keipilot_mc26p_${H}_$s
       done
       uv run python tools/tl_stand_report.py runs/steps/gpu/keipilot_mc22p_${H}_hidden_right_keiview \
           runs/steps/gpu/keipilot_mc26p_${H}_hidden_right_keiview; }
tl | tee runs/twopc/tl_r25e.txt
hold() {   # Sapporo's give-way (mc22p under label version 9: 29 / 107 made, 26 / 60 of those held for 1 s), then the zebras past a turn
  local s
  uv run python tools/hold_delay_report.py --group give $S9/keipilot_mc22p_${H}_sapporo \
      $S9/keipilot_mc26p_${H}_sapporo
  for s in bigjunction hidden_right; do
    uv run python tools/hold_delay_report.py --group cw runs/steps/mac/keipilot_mc22p_${H}_$s \
        runs/steps/mac/keipilot_mc26p_${H}_$s
  done
  for s in hidden_right crosswalks; do
    uv run python tools/hold_delay_report.py --group cw runs/steps/gpu/keipilot_mc22p_${H}_${s}_keiview \
        runs/steps/gpu/keipilot_mc26p_${H}_${s}_keiview
  done
}
hold | tee runs/twopc/hold_r25e.txt
echo MC_ROUND25_EVAL_DONE
