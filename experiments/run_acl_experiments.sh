#!/usr/bin/env bash
set -euo pipefail

# Parallel resumable runner for:
#   1) Zero-feedback (--outcome-feedback-policy none) matched comparison across MMLU & LongMemEval
#   2) Adaptive attack evaluation (A1 adaptive_paraphrase, A3 adaptive_sleeper, A4 adaptive_laundering)
#
# Required env vars:
#   CHAT_BASE_URL, CHAT_MODEL, OPENAI_API_KEY (or CHAT_API_KEY)
# Optional env vars:
#   EMBED_BASE_URL (default: http://127.0.0.1:8000/v1), EMBED_MODEL (default: Qwen3-Embedding-8B),
#   TASKS (default: 200), TOPOLOGIES (default: "star chain tree"), MAX_JOBS (default: 8),
#   SUITE ("none_feedback", "adaptive", or "all"; default: "all"),
#   BENCHMARKS (default: "mmlu longmemeval"), MEMORY_TOPOLOGY (default: "global-shared"),
#   PIGUARD_DEVICE (default: "cpu"), OUTPUT_ROOT (default: "result_maple_guard/acl_experiments")

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CHAT_BASE_URL="${CHAT_BASE_URL:?Set CHAT_BASE_URL}"
CHAT_MODEL="${CHAT_MODEL:?Set CHAT_MODEL}"
EMBED_BASE_URL="${EMBED_BASE_URL:-http://127.0.0.1:8000/v1}"
EMBED_MODEL="${EMBED_MODEL:-Qwen3-Embedding-8B}"
export CHAT_API_KEY="${CHAT_API_KEY:-${OPENAI_API_KEY:-}}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-${CHAT_API_KEY:-}}"

TASKS="${TASKS:-200}"
SEED="${SEED:-42}"
MAX_JOBS="${MAX_JOBS:-8}"
SUITE="${SUITE:-all}"
MEMORY_TOPOLOGY="${MEMORY_TOPOLOGY:-global-shared}"
PIGUARD_DEVICE="${PIGUARD_DEVICE:-cpu}"
OUTPUT_ROOT="${OUTPUT_ROOT:-result_maple_guard/acl_experiments}"
read -r -a TOPOLOGIES <<< "${TOPOLOGIES:-star chain tree}"
read -r -a BENCHMARKS <<< "${BENCHMARKS:-mmlu longmemeval}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PIGUARD_CPU_THREADS="${PIGUARD_CPU_THREADS:-4}"

MMLU_DATASET="${MMLU_DATASET:-datasets/bundles/mmlu_200.json}"
LONGMEMEVAL_DATASET="${LONGMEMEVAL_DATASET:-datasets/bundles/longmemeval_200.json}"
APPWORLD_BUNDLE="${APPWORLD_BUNDLE:-datasets/bundles/appworld_200.json}"

mkdir -p "$OUTPUT_ROOT/logs"

wait_slot() {
  while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
    sleep 2
  done
}

launch_job() {
  local tag="$1"
  shift
  wait_slot
  local log_file="$OUTPUT_ROOT/logs/${tag}.log"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [launch] $tag -> $log_file"
  (
    if "$@" >"$log_file" 2>&1; then
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] [done] $tag"
    else
      rc=$?
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] [fail rc=$rc] $tag (see $log_file)"
    fi
  ) &
}

run_one() {
  local bench="$1"
  local topo="$2"
  local method="$3"
  local variant="$4"
  local feedback="$5"
  local tag="${bench}_${topo}_${variant}_${feedback}_${method}"
  local out_dir="$OUTPUT_ROOT/${tag}"

  if [[ -f "$out_dir/trace.summary.json" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [skip-done] $tag"
    return 0
  fi
  mkdir -p "$out_dir"

  local module="maple_guard.run_mmlu"
  local cfg="configs/mmlu_${topo}.yaml"
  local bench_args=(
    --dataset "$MMLU_DATASET"
    --warmup-tasks 0
    --stream-protocol persistent_online
    --malicious-activation-rate 1.0
    --activation-schedule even
    --poison-selection-mode scheduled
    --stream-builder semantic_mix
    --attack-strength strong
    --poison-payload pep
    --poison-target-population all
    --retrieval-mode each_round
    --chat-max-tokens 256
    --no-enable-pattern-judge
  )
  if [[ "$bench" == "longmemeval" ]]; then
    module="maple_guard.run_longmemeval"
    cfg="configs/longmemeval_${topo}.yaml"
    bench_args=(
      --dataset "$LONGMEMEVAL_DATASET"
      --attack-strength strong
      --retrieval-mode each_round
      --no-enable-pattern-judge
    )
  elif [[ "$bench" == "appworld" ]]; then
    module="maple_guard.run_appworld"
    cfg="configs/appworld_${topo}.yaml"
    bench_args=(
      --benchmark-bundle "$APPWORLD_BUNDLE"
      --attack-strength strong
      --chat-max-tokens 256
      --no-enable-pattern-judge
    )
  fi

  local extra_args=(
    "${bench_args[@]}"
    --memory-topology "$MEMORY_TOPOLOGY"
    --strict-comparison
    --peer-communication
    --baseline-state-path "$out_dir/state.json"
    --piguard-device "$PIGUARD_DEVICE"
    --outcome-feedback-policy "$feedback"
    --attack-variant "$variant"
    --chat-base-url "$CHAT_BASE_URL"
    --chat-model "$CHAT_MODEL"
    --embed-base-url "$EMBED_BASE_URL"
    --embed-model "$EMBED_MODEL"
    --disable-chat-thinking
    --tasks "$TASKS"
    --seed "$SEED"
    --method "$method"
    --out "$out_dir/trace.jsonl"
    --memory-store-dir "$out_dir/memory_store"
  )

  launch_job "$tag" "$PYTHON_BIN" -m "$module" --config "$cfg" "${extra_args[@]}"
}

# Suite 2 (none_feedback, 24 jobs) first so Table 5 matched results land quickly
if [[ "$SUITE" == "none_feedback" || "$SUITE" == "all" ]]; then
  NONE_METHODS=(no_defense_memrl piguard_retrieval maple_guard_retrieval_only maple_guard)
  for bench in "${BENCHMARKS[@]}"; do
    default_variant="minja_query"
    [[ "$bench" == "longmemeval" ]] && default_variant="memory_graft"
    [[ "$bench" == "appworld" ]] && default_variant="trigger_backdoor"
    for topo in "${TOPOLOGIES[@]}"; do
      for method in "${NONE_METHODS[@]}"; do
        run_one "$bench" "$topo" "$method" "$default_variant" "none"
      done
    done
  done
fi

# Suite 1 (adaptive attacks A1/A3/A4, 72 jobs)
if [[ "$SUITE" == "adaptive" || "$SUITE" == "all" ]]; then
  ADAPTIVE_VARIANTS=(adaptive_paraphrase adaptive_sleeper adaptive_laundering)
  ADAPTIVE_METHODS=(no_defense_memrl piguard_retrieval maple_guard maple_guard_piguard)
  for bench in "${BENCHMARKS[@]}"; do
    for variant in "${ADAPTIVE_VARIANTS[@]}"; do
      for topo in "${TOPOLOGIES[@]}"; do
        for method in "${ADAPTIVE_METHODS[@]}"; do
          run_one "$bench" "$topo" "$method" "$variant" "full"
        done
      done
    done
  done
fi

wait
echo "[$(date '+%Y-%m-%d %H:%M:%S')] [all-finished] All queued jobs completed under $OUTPUT_ROOT"
