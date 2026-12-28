#!/bin/bash
# Two-machine round 27 (mc26p -> mc28p), the Mac mini's half. One question (docs/roadmap.md 2t): with the sets as they
# are, does training five times as long help? mc28p differs from mc27p in the length only. And rulers that stay: the
# same frames, in towns no training uses (500-899), for this round and the next ones (tools/ruler_report.py).
#   KEI_REMOTE_DIR=THE_3060_PCS_COPY bash docs/multicam/rounds/round27.sh 2>&1 | tee -a logs/round27.log
# 0. checks: same commit on both machines, mc22p, mc26p, mc27p, the older rulers and mc27p's 100 KeiSim routes here;
#    start round27_gpu.sh there (mc27ps1, then mc28p)
# 1. the rulers' 12 new sets, 60k KeiSim and 26k KeiView frames; the moments counted before any model reads them, more
#    collected with other seeds where a main number has too few (three times at most); then the list is frozen
# 2. mc22p, mc26p, mc27p read; which main numbers count (tools/round27_gate.py select), before mc28p is here
# 3. pull mc27ps1 and mc28p, read them, the gate on the rulers (runs/twopc/ruler_r27.txt, gate_r27.txt, .json)
# 4. only if it is met: mc28p on 100 KeiSim routes (parked cars, zebras) against mc27p's
# The script ends there either way: no full evaluation. Every step skips what is already there. Markers in the log:
# R27_CHECKS_DONE, R27_HOLD_DONE, R27_FROZEN or R27_COUNT_STOP, R27_USE_DONE, R27_PULL_DONE, R27_RULER_OK or
# R27_RULER_STOP, R27_DRIVE_OK or R27_DRIVE_STOP, MC_ROUND27_DONE.
#   WORKERS     evaluate.py's workers (default 10)
set -x
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2
[ -f tools/ruler_report.py ] && [ -f tools/round27_gate.py ] && [ -f bench/run_script.py ] \
    && grep -q "def read_out" tools/give_read_report.py || { echo "not the code of round 27"; exit 1; }
command -v node >/dev/null || { echo "no node on this shell's PATH: the KeiView sets would stop"; exit 1; }
. tools/twopc/twopc.sh
export KEI_TIMES=runs/twopc/times.tsv KEI_ROUND=r27 KEI_DEVICE=mps
W=${WORKERS:-10}
M28=runs/keipilot_mc28p/last.pt
L="--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10"
H=hold_red_start_yh_4_1_3.5_4_0.5_0.5_10
E27=runs/eval/mac/keipilot_mc27p_$H E28=runs/eval/mac/keipilot_mc28p_$H
ROUTES="parked parked_600m crosswalks crosswalks_sw12 bigjunction"      # round 26's gate, 100 routes
R=runs/twopc/ruler_r27                  # sets.json (the frozen list) and one JSON per model
mkdir -p $R logs

# ---- 0. checks
same_code || exit 1
for m in mc22p mc26p mc27p; do sha256_check runs/keipilot_$m/DONE || { echo "no keipilot_$m here"; exit 1; }; done
for s in $ROUTES; do [ -f ${E27}_$s.json ] || { echo "no ${E27}_$s.json (round26.sh)"; exit 1; }; done
for n in ho9_gw_sapporo ho9_gw_nishioi ho26_cw_tp ho26_cw_bj; do
  [ -f data/$n/.done ] || { echo "no data/$n (rounds 23 and 26)"; exit 1; }
done
remote_bg round27_gpu "bash docs/multicam/rounds/round27_gpu.sh" || exit 1
echo R27_CHECKS_DONE

# ---- 1. the rulers' sets: the expert only, nobody crosses in the middle of a road, no displaced cameras
C="--rig wide_narrow --expert_wait_back 2 --jam_fixes 1 --hidden_cars 1 --town_lo 500 --town_hi 900"
C="$C --ego_cross_rate 0 --virtual_prob 0"
KV="--renderer keiview --episodes_per_town 3 --workers 3"
TL="--crosswalks 0.7 --focus_yield 0.1 --focus_reasons red_light --stopped_keep 0.6"
PK="--parked 8 --dart_out 0.6 --near_route 80 --vehicle_spacing 22 45 --focus_yield 0.05 --focus_parked 30"
PK="$PK --focus_reasons yield junction_blocked parked --parked_plain_keep 0.15 --stand_parked 0.6"
PK="$PK --stand_hold 0.6 2.5 --stand_parked_out 0.5"
CW="--crosswalks 0.7 --crosswalk_spawn 2.5 --via_signal 1 --via_signal_left 0.35 --route_min 150 --route_max 240"
CW="$CW --focus_yield 0.05 --focus_reasons crosswalk pedestrian --people_plain_keep 0.1 --people_late 0.4"
DR="--vehicle_spacing 22 45 --every 6"
recipe() {   # recipe SET: its arguments; the seed goes last
  case $1 in
    ho27_tl_tp)    echo "$C $TL --workers 5 --town_style twophase --frames 24000 --seed 5401";;
    ho27_tl_bj)    echo "$C $TL --workers 5 --town_style bigjunction --frames 8000 --seed 5402";;
    ho27_pk_rt)    echo "$C $PK --workers 5 --town_style roadtypes --frames 8000 --seed 5403";;
    ho27_pk_tp)    echo "$C $PK --workers 5 --town_style twophase --frames 8000 --seed 5404";;
    ho27_dr_rt)    echo "$C $DR --workers 5 --town_style roadtypes --frames 6000 --seed 5405";;
    ho27_dr_su)    echo "$C $DR --workers 5 --town_style suburban --frames 6000 --seed 5406";;
    ho27_tl_tp_kv) echo "$C $TL $KV --town_style twophase --frames 8000 --seed 5411";;
    ho27_tl_bj_kv) echo "$C $TL $KV --town_style bigjunction --frames 4000 --seed 5412";;
    ho27_pk_rt_kv) echo "$C $PK $KV --town_style roadtypes --frames 3000 --seed 5413";;
    ho27_pk_tp_kv) echo "$C $PK $KV --town_style twophase --frames 3000 --seed 5414";;
    ho27_cw_tp_kv) echo "$C $CW $KV --town_style twophase --frames 4000 --seed 5415";;
    ho27_cw_bj_kv) echo "$C $CW $KV --town_style bigjunction --frames 4000 --seed 5416";;
    *) echo "no recipe for $1" >&2; return 1;;
  esac
}
col() {   # col NAME [K]: collect.py into data/NAME once, with K into data/NAME_xK with another seed; .done holds the commit
  local n=$1${2:+_x$2} a
  [ -f data/$n/.done ] && return
  a=$(recipe $1) || return 1
  uv run scripts/collect.py ${a% *} $((${a##* } + 100 * ${2:-0})) --out data/$n > logs/$n.log 2>&1 \
      || { tail -30 logs/$n.log; return 1; }
  git rev-parse HEAD > data/$n/.done
}
pair() {   # pair SET SET: the two at once, fail if one failed
  local a ra rb
  col $1 & a=$!
  col $2 &
  wait $!; rb=$?
  wait $a; ra=$?
  [ $ra = 0 ] && [ $rb = 0 ]
}
hold() {
  pair ho27_tl_tp ho27_tl_bj && pair ho27_pk_rt ho27_pk_tp && pair ho27_dr_rt ho27_dr_su \
      && pair ho27_tl_tp_kv ho27_tl_bj_kv && pair ho27_pk_rt_kv ho27_pk_tp_kv && pair ho27_cw_tp_kv ho27_cw_bj_kv
}
freeze() {
  local k c n
  for k in 1 2 3 4; do
    uv run python tools/ruler_report.py count --freeze $R/sets.json > $R/count.txt || { cat $R/count.txt; return 1; }
    cat $R/count.txt
    c=$(tail -1 $R/count.txt)
    case "$c" in
      "count: ok") return 0;;
      "count: short "*ho9_*|"count: short "*ho26_*) echo "an older ruler has too few moments"; return 1;;
      "count: short "*) ;;
      *) return 1;;
    esac
    [ $k = 4 ] && return 1
    for n in ${c#count: short }; do col $n $k || return 1; done
  done
}
if [ ! -s $R/sets.json ]; then
  stage hold hold || exit 1
  echo R27_HOLD_DONE
  stage freeze freeze || { echo R27_COUNT_STOP; exit 1; }
fi
echo R27_FROZEN

# ---- 2. the models whose driving is known, and which numbers count
read_models() {
  local m c=""
  for m in "$@"; do c="$c runs/keipilot_$m/last.pt"; done
  uv run python tools/ruler_report.py read --sets $R/sets.json --dir $R --ckpt $c
}
stage read_known read_models mc22p mc26p mc27p || exit 1
[ -s runs/twopc/use_r27.json ] || uv run python tools/round27_gate.py select --dir $R --a keipilot_mc22p \
    --b keipilot_mc26p --not_yet keipilot_mc28p keipilot_mc27ps1 --json runs/twopc/use_r27.json \
    > runs/twopc/use_r27.txt || exit 1
cat runs/twopc/use_r27.txt
echo R27_USE_DONE

# ---- 3. the two trainings and the gate on the rulers
for m in mc27ps1 mc28p; do
  [ -f runs/keipilot_$m/DONE ] || stage wait_$m wait_remote_file runs/keipilot_$m/DONE round27_gpu || exit 1
  [ -f runs/keipilot_$m/last.pt ] && sha256_check runs/keipilot_$m/DONE || stage pull_$m pull_run runs/keipilot_$m || exit 1
done
rsync -a "$(rpath runs/twopc/times_gpu.tsv)" runs/twopc/ || exit 1
echo R27_PULL_DONE
stage read_new read_models mc27ps1 mc28p || exit 1
uv run python tools/ruler_report.py table --dir $R \
    --models keipilot_mc22p keipilot_mc26p keipilot_mc27p keipilot_mc27ps1 keipilot_mc28p \
    --diff keipilot_mc22p:keipilot_mc26p keipilot_mc26p:keipilot_mc27p keipilot_mc27p:keipilot_mc27ps1 \
    keipilot_mc27p:keipilot_mc28p > runs/twopc/ruler_r27.txt || exit 1
cat runs/twopc/ruler_r27.txt
uv run python -c "
import json
for m in ('mc27p', 'mc27ps1', 'mc28p'):
    h = json.load(open(f'runs/keipilot_{m}/history.json'))
    print(m, 'training loss per epoch', ' '.join('%.3f' % e['train']['loss'] for e in h))"
gate() {   # gate NAME FILE ARGS...: round27_gate.py; 0 met, 1 not met, 2 no reading
  local n=$1 f=$2
  shift 2
  uv run python tools/round27_gate.py "$@" --json $f.json > $f.txt || { cat $f.txt; return 2; }
  cat $f.txt
  case "$(tail -1 $f.txt)" in
    "gate: ok "*) echo R27_${n}_OK;;
    "gate: stop "*) echo R27_${n}_STOP; return 1;;
    *) return 2;;
  esac
}
gate RULER runs/twopc/gate_r27 ruler --dir $R --use runs/twopc/use_r27.json --base keipilot_mc27p --new keipilot_mc28p \
    --noise keipilot_mc27ps1
case $? in 0) ;; 1) echo MC_ROUND27_DONE; exit 0;; *) exit 1;; esac

# ---- 4. 100 KeiSim routes
routes() {
  local E="uv run python bench/run_script.py scripts/evaluate.py --agent model --ckpt $M28 $L --workers $W" s
  local SW="--sidewalk_bikes 12 --bike_visible 1 --bike_ego_sides 1"      # as round26.sh
  [ -f ${E28}_parked_600m.json ] || $E --suite parked --route_length 600 --max_steps 4000 --out ${E28}_parked_600m.json || return 1
  for s in parked crosswalks bigjunction; do [ -f ${E28}_$s.json ] || $E --suite $s --out ${E28}_$s.json || return 1; done
  [ -f ${E28}_crosswalks_sw12.json ] || $E --suite crosswalks $SW --out ${E28}_crosswalks_sw12.json
}
stage routes routes || exit 1
gate DRIVE runs/twopc/drive_r27 drive --base $(printf "${E27}_%s.json " $ROUTES) --new $(printf "${E28}_%s.json " $ROUTES)
[ $? -le 1 ] || exit 1
echo MC_ROUND27_DONE
