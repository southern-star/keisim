#!/bin/bash
# The whole benchmark, with fixed conditions, on any machine (Linux + CUDA, macOS + MPS, or CPU only).
# Results: bench/results/<name>/*.json and summary.md (bench/summarize.py). See bench/BENCHMARK.md for what each
# number means and how it is measured.
#
#   bash setup.sh                       # once: uv environment (CUDA build from nvidia-smi, else CPU; the macOS CPU build has MPS)
#   bash bench/run_all.sh <name>        # e.g. macmini-m6, rtx3060
#
# Environment: WORKERS (collect / eval processes, default 10), SKIP_CPU_EVAL=1 (skip the slow CPU eval),
# SCALE=1 (also the training-memory-vs-data test: collects 40k frames, ~1 GB, and trains on it).
# Run on a quiet machine (no other heavy programs): the memory peaks are taken system-wide.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?usage: bash bench/run_all.sh <name>}
WORKERS=${WORKERS:-10}
OUT=bench/results/$NAME
DATA=bench/data
CKPT=runs/keipilot_mc.pt
mkdir -p "$OUT" "$DATA" runs
export PATH="$HOME/.local/bin:$PATH"
MW=(python3 bench/memwatch.py)
PY=(uv run python)
log() { echo "==> [$(date +%H:%M:%S)] $*"; }

if [ ! -f "$CKPT" ]; then
    log "downloading KeiPilot Mc v0.13.0"
    curl -sSL -o "$CKPT" https://github.com/southern-star/keisim/releases/download/v0.13.0/keipilot_mc.pt
fi
ACC=$("${PY[@]}" -c "import sys; sys.path.insert(0, 'bench'); import common; print(common.accel() or 'none')" 2>/dev/null | tail -1)
log "accelerator: $ACC, workers: $WORKERS"
git rev-parse HEAD > "$OUT/commit.txt"
uv pip freeze > "$OUT/packages.txt" 2>/dev/null || true

# 1. simulator speed (1 process, median of 3)
log "1 simulator speed"
"${MW[@]}" "$OUT/mem_sim.json" -- "${PY[@]}" bench/sim_speed.py "$OUT/sim.json" --reps 3

# 2. inference latency (CPU and accelerator)
log "2 inference"
"${MW[@]}" "$OUT/mem_infer.json" -- "${PY[@]}" bench/bench_infer.py "$CKPT" "$OUT/infer.json"

# 3. one training step, compute only (accelerator)
if [ "$ACC" != none ]; then
    log "3 training step (compute only)"
    "${PY[@]}" bench/bench_train_step.py "$CKPT" "$OUT/train_step.json" --bs 32 --n 10
fi

# 4. expert data collection: 4000 frames, KeiPilot Mc's two cameras, 3 runs (the first one's data is used below)
COL=(scripts/collect.py --mode expert --rig wide_narrow --frames 4000 --workers "$WORKERS" --town_lo 0 --town_hi 40 --seed 1)
for r in 1 2 3; do
    log "4 collect run $r"
    rm -rf "$DATA/collect_r$r"
    "${MW[@]}" "$OUT/collect_r$r.json" -- uv run "${COL[@]}" --out "$DATA/collect_r$r" > "$OUT/collect_r$r.log" 2>&1
    [ "$r" = 1 ] || rm -rf "$DATA/collect_r$r"
done
du -sk "$DATA/collect_r1" | awk '{print $1}' > "$OUT/collect_kb.txt"

# 5. training with scripts/train.py on that data: bs 32, 6 loader workers, 60 iterations, from the checkpoint
TR=(scripts/train.py --data "$DATA/collect_r1" --epochs 1 --bs 32 --workers 6 --max_iters 60 --speed_input --mem_input
    --aux_weight 0.5 --tl_visible --init "$CKPT")
train() {   # tag device [KEI_AMP]
    log "5 train.py $1"
    rm -rf "bench/train_$1"
    KEI_AMP=${3:-off} KEI_STEP_TIMES="$OUT/train_$1_steps.json" "${MW[@]}" "$OUT/mem_train_$1.json" -- \
        "${PY[@]}" bench/run_script.py "${TR[@]}" --device "$2" --out "bench/train_$1" > "$OUT/train_$1.log" 2>&1
    cp "bench/train_$1/history.json" "$OUT/train_$1_history.json"
    rm -rf "bench/train_$1"
}
if [ "$ACC" != none ]; then train "$ACC" "$ACC"; fi
if [ "$ACC" = mps ]; then train mps_bf16 mps bf16; fi
train cpu cpu

# 6. closed-loop evaluation: the test suite (20 routes x 600 m), KeiPilot Mc with the start hold, one torch thread per worker
EV=(bench/run_script.py scripts/evaluate.py --agent model --ckpt "$CKPT" --rig wide_narrow --suite test --start_hold
    --workers "$WORKERS")
evaluate() {   # tag device
    log "6 evaluate $1"
    OMP_NUM_THREADS=1 KEI_DEVICE=$2 "${MW[@]}" "$OUT/mem_eval_$1.json" -- \
        "${PY[@]}" "${EV[@]}" --tag "bench_${NAME}_$1" --out "$OUT/eval_$1.json" > "$OUT/eval_$1.log" 2>&1
}
if [ "$ACC" != none ]; then evaluate "$ACC" "$ACC"; fi
[ "${SKIP_CPU_EVAL:-0}" = 1 ] || evaluate cpu cpu

# 7. optional: training memory against the data size (10x the data, with and without --mmap; bs 48, 8 loaders)
if [ "${SCALE:-0}" = 1 ] && [ "$ACC" != none ]; then
    [ -d "$DATA/collect_40k" ] || { log "7 collect 40k"; uv run scripts/collect.py --mode expert --rig wide_narrow \
        --frames 40000 --workers "$WORKERS" --town_lo 0 --town_hi 200 --seed 7 --out "$DATA/collect_40k" > /dev/null 2>&1; }
    for d in collect_r1 collect_40k; do
        for mm in "" --mmap; do
            tag=${d}${mm:+_mmap}
            log "7 train memory $tag"
            "${MW[@]}" "$OUT/mem_scale_$tag.json" -- "${PY[@]}" bench/run_script.py scripts/train.py --data "$DATA/$d" \
                --out "bench/train_scale" --epochs 1 --bs 48 --workers 8 --max_iters 40 --device "$ACC" --speed_input \
                --mem_input --aux_weight 0.5 --tl_visible --init "$CKPT" $mm > /dev/null 2>&1
            rm -rf bench/train_scale
        done
    done
    "${PY[@]}" bench/dataset_bytes.py "$DATA/collect_40k" "$OUT/dataset_bytes.json"
fi

log "summary"
python3 bench/summarize.py "$OUT"
log "done: $OUT/summary.md"
