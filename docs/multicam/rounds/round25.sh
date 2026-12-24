#!/bin/bash
# Two-machine round 25 (mc22p -> mc26p), the Mac mini's half. Topic: parked cars (docs/roadmap.md 2r). mc22p completes
# 26 of the 40 KeiSim routes with parked cars (the expert 40): it stands behind them for good though nobody comes (5),
# moves out too late in alleys (3), and does not slow for an oncoming car out round its own parked cars (3).
# In round 17's sets a car standing behind parked cars waited in 360 frames and set off in 71 (about 40 episodes).
# What changes, in the data only: twice the parked cars and more traffic near the route (--parked 8 --near_route 80
# --vehicle_spacing 22 45), the car made to stand behind the ones it could pass (--stand_parked), and few of the
# frames that show none of the scenes meant (--parked_plain_keep). mc26p starts from mc22p and trains on mc24p's sets
# (rounds 17-23) + these. TrafficConfig.ego_patience_s stays 0 here and in the evaluation: with it the expert's "go"
# turns into "wait" while the picture stays the same.
#   KEI_REMOTE_DIR=workspace/ClaudeDesktop/20261025_MultiCam bash docs/multicam/rounds/round25.sh 2>&1 | tee -a logs/round25.log
# 0. checks: same commit on both machines, mc22p and its results here; start round25_gpu.sh there
# 1. data (Mac, KeiSim): the expert in road-types towns (alleys) 25k and two-phase towns 15k, mc22p's DAgger 10k each
#    (at the same time). The scenes of each set: runs/twopc/scenes_r25.txt
# 2. push the sets; the 3060 PC trains mc26p, 4 x 200k
# 3. pull mc26p (DONE: sha256 of last.pt); the gate: the 40 routes (runs/twopc/gate_r25.txt, .json). At least NEED
#    completed: R25_GATE_OK, else R25_GATE_STOP. The script ends here either way; no full evaluation
# 4. for the record: the held-out give-way moments, mc22p, mc24p, mc26p (runs/twopc/give_r25.txt)
# Every step skips what is already there. Markers in the log: R25_CHECKS_DONE, R25_COLLECT_DONE, R25_PUSH_DONE,
# R25_PULL_DONE, R25_GATE_OK or R25_GATE_STOP, MC_ROUND25_DONE.
#   NEED        routes of the 40 that mc26p must complete (default 33: with 8 better and 1 worse, p = 0.04)
#   WORKERS     evaluate.py's workers (default 10)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
grep -q -- "--stand_parked" scripts/collect.py && grep -q -- "--parked_plain_keep" scripts/collect.py \
    && [ -f tools/parked_report.py ] && [ -f bench/run_script.py ] || { echo "not the code of round 25"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r25 KEI_DEVICE=mps
W=${WORKERS:-10} NEED=${NEED:-33}
M22=runs/keipilot_mc22p/last.pt         # v0.15.0: the init of mc26p, the DAgger's driver
M24=runs/keipilot_mc24p/last.pt
M26=runs/keipilot_mc26p/last.pt
HO="data/ho9_gw_sapporo data/ho9_gw_nishioi"     # the held-out sets: never in a training
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
E22=runs/eval/mac/keipilot_mc22p_$H E26=runs/eval/mac/keipilot_mc26p_$H
mkdir -p runs/twopc logs

# ---- 0. checks
same_code || exit 1
for m in keipilot_mc22p keipilot_mc24p; do sha256_check runs/$m/DONE || { echo "no $m here"; exit 1; }; done
for s in parked parked_600m; do [ -f ${E22}_$s.json ] || { echo "no ${E22}_$s.json (round 21)"; exit 1; }; done
remote_bg round25_gpu "bash docs/multicam/rounds/round25_gpu.sh" || exit 1
echo R25_CHECKS_DONE

# ---- 1. data (the set names are also round25_gpu.sh's SETS); round25_gpu.sh has the same PK
RT="--town_style roadtypes --jam_fixes 1"
TP="--town_style twophase --jam_fixes 1"
PK="--rig wide_narrow --expert_wait_back 2 --hidden_cars 1 --parked 8 --dart_out 0.6 --near_route 80"
PK="$PK --vehicle_spacing 22 45 --focus_yield 0.05 --focus_parked 30 --focus_reasons yield junction_blocked parked"
PK="$PK --parked_plain_keep 0.15 --stand_parked 0.6 --stand_hold 0.6 2.5"
G="--mode dagger --ckpt $M22 --device mps --freeze_takeover 4 --freeze_reasons curve cruise crossing parked"
SETS="mc_r25_pk_rt_expert mc_r25_pk_tp_expert mc_r25_pk_rt_dagger_mc22p mc_r25_pk_tp_dagger_mc22p"
col() {   # col NAME ARGS...: collect.py into data/NAME once; .done holds the commit
  local n=$1; shift
  [ -f data/$n/.done ] && return
  uv run scripts/collect.py "$@" --out data/$n > logs/$n.log 2>&1 || { tail -30 logs/$n.log; return 1; }
  git rev-parse HEAD > data/$n/.done
}
collect() {
  local a b ra rb
  col mc_r25_pk_rt_expert $RT $PK --frames 25000 --workers 10 --seed 5201 || return 1
  col mc_r25_pk_tp_expert $TP $PK --frames 15000 --workers 10 --seed 5202 || return 1
  col mc_r25_pk_rt_dagger_mc22p $RT $PK $G --frames 10000 --workers 5 --seed 5203 & a=$!
  col mc_r25_pk_tp_dagger_mc22p $TP $PK $G --frames 10000 --workers 5 --seed 5204 & b=$!
  wait $a; ra=$?
  wait $b; rb=$?
  [ $ra = 0 ] && [ $rb = 0 ]
}
missing() { local n; for n in $SETS; do [ -f data/$n/.done ] || return 0; done; return 1; }
if missing; then stage collect collect || exit 1; fi
for n in $SETS; do echo "== $n"; grep -A1 "^parked cars:" logs/$n.log; done | tee runs/twopc/scenes_r25.txt
echo R25_COLLECT_DONE

# ---- 2. to the 3060 PC (it trains when these and its KeiView sets are there)
push() { local n; for n in $SETS; do push_set data/$n || return 1; done; }
stage push push || exit 1
echo R25_PUSH_DONE

# ---- 3. mc26p and the gate
[ -f runs/keipilot_mc26p/DONE ] || stage wait_train wait_remote_file runs/keipilot_mc26p/DONE round25_gpu || exit 1
[ -f $M26 ] && sha256_check runs/keipilot_mc26p/DONE || stage pull pull_run runs/keipilot_mc26p || exit 1
echo R25_PULL_DONE
parked() {
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $M26 $L --workers $W --suite parked"
  [ -f ${E26}_parked_600m.json ] || $E --route_length 600 --max_steps 4000 --out ${E26}_parked_600m.json || return 1
  [ -f ${E26}_parked.json ] || $E --out ${E26}_parked.json
}
stage gate parked || exit 1
uv run python tools/parked_report.py --base ${E22}_parked.json ${E22}_parked_600m.json \
    --new ${E26}_parked.json ${E26}_parked_600m.json --need $NEED --json runs/twopc/gate_r25.json \
    > runs/twopc/gate_r25.txt || exit 1
cat runs/twopc/gate_r25.txt
case "$(tail -1 runs/twopc/gate_r25.txt)" in
  "gate: ok "*) echo R25_GATE_OK;;
  "gate: stop "*) echo R25_GATE_STOP;;
  *) echo "no reading of runs/twopc/gate_r25.txt"; exit 1;;
esac

# ---- 4. the give-way reading, for the record
[ -s runs/twopc/give_r25.json ] || { stage give uv run python tools/give_read_report.py report --sets $HO \
    --ckpt $M22 $M24 $M26 --device mps --json runs/twopc/give_r25.json > runs/twopc/give_r25.txt \
    || { rm -f runs/twopc/give_r25.json; exit 1; }; }
cat runs/twopc/give_r25.txt
echo MC_ROUND25_DONE
