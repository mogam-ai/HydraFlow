#!/bin/bash
# Generate every sequence pool the paper reports on (n=5000, nfe=50).
#
#   HYDRAFLOW_GPUS="0 1 2" ./run_generate.sh
#
# GPU indices come from HYDRAFLOW_GPUS (default "0"); jobs are dealt out
# round-robin, one queue per GPU, so this runs on a single card or on several.
#
# Cost is very uneven. uncond, Logit-CFG, PFG and D-CFG take two backbone
# passes per step and finish in minutes. DGM-post adds a guidance network.
# PG-rate evaluates the rate head at every candidate substitution, so it costs
# roughly L+1 passes per step and is the long pole by a wide margin -- it is
# listed last so the cheap pools land first, and it spreads over separate GPUs
# when enough are given.
#
# DGM-post at gamma=1 is also run at seed 43. Two invocations at a fixed seed
# already differ (the sampler is not bit-reproducible under bf16), so this
# replicate gives an explicit run-to-run bound to quote alongside the
# per-method numbers.
#
# DGM-rate is not generated. It shares one trained rate network and one code
# path with PG-rate and differs only in whether the guidance exponent is
# args.guidance_scale or fixed at 1, so at guidance_scale=1 the two are the
# same computation; the paper reports them as one row.
set -u

cd "${HYDRAFLOW_EXPERIMENT_DIR:?set HYDRAFLOW_EXPERIMENT_DIR to this experiment directory}"
PY="${PYTHON_BIN:-python}"
OUT="${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA/compare"
LOG="$OUT/genlogs_n5000"
N=5000
N_UNCOND=20000   # compute_pass_yield.py --n-uncond: the baseline pass rate is a
                 # rare event (~5%), so the uncond pool is scored at 20k
NFE=50

# The rate head's candidate-substitution batch is n_chunk * L rows. Left
# unchunked it can exceed what the Hydra SSD kernel handles on some GPUs and
# fault with an illegal memory access; chunking splits independent rows, so it
# changes float reduction order but not the computation. Set to 0 to disable.
RATE_CHUNK="${HYDRAFLOW_RATE_CHUNK:-2500}"
EXTRA=""
[ "$RATE_CHUNK" -gt 0 ] && EXTRA="--rate-chunk-size $RATE_CHUNK"

read -r -a GPUS <<< "${HYDRAFLOW_GPUS:-0}"
NGPU=${#GPUS[@]}
mkdir -p "$LOG"

# method scale seed n -- cheapest first, PG-rate last
JOBS=(
  "uncond   1.0 42 $N"
  "uncond   1.0 42 $N_UNCOND"
  "cond     1.0 42 $N"  "cond     2.0 42 $N"  "cond     3.0 42 $N"
  "pfg      1.0 42 $N"  "pfg      2.0 42 $N"  "pfg      3.0 42 $N"
  "dcfg     1.0 42 $N"  "dcfg     2.0 42 $N"  "dcfg     3.0 42 $N"
  "dgm_post 1.0 42 $N"  "dgm_post 2.0 42 $N"  "dgm_post 3.0 42 $N"
  "dgm_post 1.0 43 $N"
  "pg       1.0 42 $N"  "pg       2.0 42 $N"  "pg       3.0 42 $N"
)

run () {  # run <gpu> <method> <scale> <seed> <n>
  local gpu=$1 method=$2 scale=$3 seed=$4 n=$5
  local tag="${method}_g${scale}_s${seed}_n${n}"
  # Skip what already exists so a rerun after one method fails does not
  # regenerate the pools that succeeded. Matches generate.py's naming:
  # the seed suffix is present only for a non-default seed.
  local sfx=""; [ "$seed" = "42" ] || sfx="_s${seed}"
  local out="$OUT/${method}_g${scale}_n${n}_nfe${NFE}${sfx}.txt"
  # generate.py writes a "# method ..." header, so count only the
  # sequence lines; a plain line count is N+1 and never matches.
  if [ -s "$out" ] && [ "$(grep -cv '^#' "$out")" -eq "$n" ]; then
    echo "[$(date +%H:%M:%S)] skip  $tag (already $n sequences)"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] start $tag on gpu$gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY generate.py \
      --method "$method" --guidance-scale "$scale" --seed "$seed" \
      --n-samples "$n" --nfe $NFE $EXTRA \
      --save-dir "$OUT" \
      > "$LOG/${tag}.log" 2>&1
  local rc=$?   # captured before any other command; $(date) below would reset $?
  if [ $rc -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] FAILED $tag rc=$rc -- see $LOG/${tag}.log"
  else
    echo "[$(date +%H:%M:%S)] done  $tag"
  fi
}

echo "[$(date +%H:%M:%S)] ${#JOBS[@]} pools over ${NGPU} gpu(s): ${GPUS[*]}"
for ((q = 0; q < NGPU; q++)); do
  (
    for ((j = q; j < ${#JOBS[@]}; j += NGPU)); do
      # shellcheck disable=SC2086
      run "${GPUS[$q]}" ${JOBS[$j]}
    done
  ) &
done
wait

echo "[$(date +%H:%M:%S)] === ${#JOBS[@]} pools complete ==="
ls "$OUT"/*_g*_nfe${NFE}*.txt 2>/dev/null | wc -l
