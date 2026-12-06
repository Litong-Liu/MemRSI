#!/usr/bin/env bash
# Evaluate one manager LoRA adapter on one benchmark on a single multi-GPU node:
#   bank -> rank -> answer -> merge -> judge -> finalize
#
# Usage: evaluation/run_eval.sh DATASET ADAPTER_DIR RUN_DIR
#
# DATASET is memgallery, memeye, locomo, memlens, longmemeval,
# longmemevalv2_web, longmemevalv2_enterprise, or personamem.  Every stage skips
# work whose outputs already exist, so an interrupted run can be resumed with
# the same command.  docs/EVALUATION.md documents the environment variables.
set -euo pipefail

usage="usage: $0 DATASET ADAPTER_DIR RUN_DIR"
DATASET=${1:?$usage}
ADAPTER=$(realpath "${2:?$usage}")
RUN=$(realpath -m "${3:?$usage}")
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EVAL="$ROOT/evaluation"

MODELS=${MODELS:-$ROOT/models}
BASE_MODEL=${BASE_MODEL:-$MODELS/Qwen3.5-9B}
WRITE_ENCODER=${WRITE_ENCODER:-$MODELS/Qwen3-VL-Embedding-2B}
GME_MODEL=${GME_MODEL:-$MODELS/gme-Qwen2-VL-2B-Instruct}
PYTHON=${PYTHON:-python}
VLLM=${VLLM:-vllm}
STAGES=${STAGES:-bank rank answer merge judge finalize}
MANAGER_VARIANT=${MANAGER_VARIANT:-$(basename "$ADAPTER")}
MANAGER_INPUT_FORMAT=${MANAGER_INPUT_FORMAT:-legacy_raw_v0}
RECONCILIATION_PACKET=${RECONCILIATION_PACKET-related_v1}
EVIDENCE_TOTAL_CHAR_CAP=${EVIDENCE_TOTAL_CHAR_CAP:-12000}
EVIDENCE_ROUND_CHAR_CAP=${EVIDENCE_ROUND_CHAR_CAP:-2000}
JUDGE_WORKERS=${JUDGE_WORKERS:-2}
AWS_REGION=${AWS_REGION:-us-west-2}
PORT=${PORT:-18000}
BANK_SHARD=${BANK_SHARD:-0/1}
# Separate compile caches keep concurrent vLLM engines from racing on one directory.
CACHE_ROOT=${CACHE_ROOT:-${TMPDIR:-/tmp}/memrsi-cache-$(id -u)}
SERVED=memrsi-manager
IFS=/ read -r bank_shard bank_shards <<<"$BANK_SHARD"

GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IFS=, read -r -a gpus <<<"$GPUS"
(( ${#gpus[@]} >= 2 )) || { echo "run_eval.sh needs at least two GPUs (GPUS=$GPUS)" >&2; exit 2; }

case "$DATASET" in
  memgallery) DATA_ROOT=${DATA_ROOT:-$ROOT/data}; external=0 ;;
  memeye|locomo) DATA_ROOT=${DATA_ROOT:-$ROOT/benchmark/data_ext/$DATASET}; external=0 ;;
  memlens|longmemeval|longmemevalv2_web|longmemevalv2_enterprise|personamem)
    DATA_ROOT=${DATA_ROOT:-$ROOT/benchmark/data_ext/$DATASET}; external=1 ;;
  *) echo "unknown dataset: $DATASET" >&2; exit 2 ;;
esac
IMAGE_ROOT=${IMAGE_ROOT:-$DATA_ROOT/image}
data_args=(--dataset "$DATASET" --data-root "$DATA_ROOT" --image-root "$IMAGE_ROOT")
if [[ "$DATASET" == locomo ]]; then
  data_args+=(--image-availability-manifest
              "${LOCOMO_IMAGE_MANIFEST:-$ROOT/benchmark/baselines/locomo_image_manifest_test.json}")
fi

export PYTHONPATH="$ROOT:$ROOT/benchmark${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

BANKS="$RUN/banks/$DATASET/MemoryR1MMMemory"
RANKINGS="$RUN/rankings/$DATASET"
SHARDS="$RUN/answers/$DATASET/shards"
PREDICTIONS="$RUN/answers/$DATASET/predictions.jsonl"
SUMMARIES="$RUN/evaluation/$DATASET"
mkdir -p "$RUN/logs"
listed=$("$PYTHON" "$EVAL/list_conversations.py" "${data_args[@]}")
mapfile -t conversations <<<"$listed"
echo "$DATASET: ${#conversations[@]} test conversations, GPUs ${gpus[*]}"

background=()
cleanup() {
  if (( ${#background[@]} )); then
    kill "${background[@]}" 2>/dev/null || true
    wait "${background[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

wait_all() {
  local status=0 pid
  for pid in "$@"; do wait "$pid" || status=1; done
  return "$status"
}

build_bank() {
  local gpu=$1 conversation=$2
  local bank="$BANKS/${conversation}_memory_bank.json"
  local manager_log="$RUN/manager_logs/$DATASET/$conversation.jsonl"
  [[ -s "$bank" ]] && return 0
  [[ -e "$manager_log" ]] && mv "$manager_log" "$manager_log.incomplete.$(date +%s)"
  CUDA_VISIBLE_DEVICES=$gpu \
  MEM_GALLERY_DATA_ROOT="$DATA_ROOT" \
  MEMENGINE_ENCODER=qwen3vl_emb MEMENGINE_QWEN3VL_EMB_PATH="$WRITE_ENCODER" \
  MEMORY_R1_TRUNCATION_TOKENIZER="$BASE_MODEL" MEMORY_R1_MANAGER_PROMPT_VERSION=original \
  MEMORY_R1_RECONCILIATION_PACKET="$RECONCILIATION_PACKET" \
  MEMORY_R1_MANAGER_MODE=api MEMORY_R1_MANAGER_MODEL="$SERVED" \
  MEMORY_R1_MANAGER_BASE_URL="http://127.0.0.1:$PORT/v1" MEMORY_R1_MANAGER_API_KEY=EMPTY \
  MEMORY_R1_MANAGER_TIMEOUT=3600 MEMORY_R1_MANAGER_EMPTY_ATTEMPTS=3 \
  MEMORY_R1_MANAGER_GRANULARITY=session MEMORY_R1_MANAGER_INPUT_FORMAT="$MANAGER_INPUT_FORMAT" \
  MEMORY_R1_MANAGER_MAX_PROMPT_LENGTH=229376 MEMORY_R1_MANAGER_MAX_TOKENS=32768 \
  MEMORY_R1_MANAGER_TEMPERATURE=0 MEMORY_R1_MANAGER_TOP_P=1.0 \
  MEMORY_R1_MANAGER_THINKING=false MEMORY_R1_MANAGER_REASONING_EFFORT=medium \
  MEMORY_R1_MANAGER_LOG="$manager_log" \
    "$PYTHON" "$ROOT/benchmark/run/run_bench.py" --llm_name qwen3.5-9b-ollama \
      --memory_name MemoryR1MMMemory --data_name "$conversation" \
      --result_dir "$RUN/build_results/$DATASET" --memory_snapshot_dir "$RUN/banks/$DATASET" \
      --retrieval_mode original_gme --manager_retrieval_mode original_gme \
      --answer_retrieval_mode original_gme --require_encoder Qwen3VLEmbeddingEncoder \
      --require_gme --seed 42 --split_file "$EVAL/empty_split.json" \
      --answer_backend ollama --answer_model unused-bank-only \
      --answer_base_url "http://127.0.0.1:$((PORT + 1))" --answer_think off \
      --answer_max_tokens 1 --answer_timeout 1 \
      >"$RUN/logs/bank/$conversation.log" 2>&1
  test -s "$bank"
}

stage_bank() {
  local pending=() i
  for ((i = bank_shard; i < ${#conversations[@]}; i += bank_shards)); do
    [[ -s "$BANKS/${conversations[$i]}_memory_bank.json" ]] || pending+=("${conversations[$i]}")
  done
  (( ${#pending[@]} )) || return 0
  mkdir -p "$RUN/banks/$DATASET" "$RUN/manager_logs/$DATASET" "$RUN/build_results/$DATASET" "$RUN/logs/bank"
  # The manager serves from the first GPU; every other GPU builds banks.
  CUDA_VISIBLE_DEVICES=${gpus[0]} VLLM_CACHE_ROOT="$CACHE_ROOT/manager/vllm" \
  TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/manager/torch" \
    "$VLLM" serve "$BASE_MODEL" --host 127.0.0.1 --port "$PORT" \
    --served-model-name "$SERVED" --dtype bfloat16 --max-model-len 262144 --max-num-seqs 8 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching --seed 42 --reasoning-parser qwen3 \
    --trust-remote-code --enable-lora --max-lora-rank 16 --lora-modules "$SERVED=$ADAPTER" \
    >"$RUN/logs/bank/vllm-manager.log" 2>&1 &
  local server=$!
  "$PYTHON" "$EVAL/bank_only_answer_stub.py" --port "$((PORT + 1))" --model unused-bank-only \
    --audit-log "$RUN/logs/bank/answer-stub.jsonl" &
  local stub=$!
  background=("$server" "$stub")
  until curl --silent --fail "http://127.0.0.1:$PORT/health" >/dev/null; do
    kill -0 "$server" 2>/dev/null || { tail -n 50 "$RUN/logs/bank/vllm-manager.log" >&2; return 1; }
    sleep 5
  done
  local workers=("${gpus[@]:1}") pids=() w
  for ((w = 0; w < ${#workers[@]}; w++)); do
    (
      for ((i = w; i < ${#pending[@]}; i += ${#workers[@]})); do
        build_bank "${workers[$w]}" "${pending[$i]}"
      done
    ) &
    pids+=($!)
  done
  local status=0
  wait_all "${pids[@]}" || status=1
  cleanup
  background=()
  return "$status"
}

stage_rank() {
  : "${GME_PYTHONPATH:?set GME_PYTHONPATH to the transformers 4.51.3 overlay (docs/EVALUATION.md)}"
  mkdir -p "$RANKINGS" "$RUN/logs/rank"
  local n=${#gpus[@]} pids=() w i
  for ((w = 0; w < n && w < ${#conversations[@]}; w++)); do
    local banks=()
    for ((i = w; i < ${#conversations[@]}; i += n)); do
      banks+=(--bank "$BANKS/${conversations[$i]}_memory_bank.json")
    done
    CUDA_VISIBLE_DEVICES=${gpus[$w]} PYTHONPATH="$GME_PYTHONPATH:$PYTHONPATH" \
      "$PYTHON" "$EVAL/rank.py" "${data_args[@]}" "${banks[@]}" --model-path "$GME_MODEL" \
      --output-dir "$RANKINGS" >"$RUN/logs/rank/worker-$w.log" 2>&1 &
    pids+=($!)
  done
  wait_all "${pids[@]}"
}

stage_answer() {
  mkdir -p "$SHARDS" "$RUN/logs/answer"
  local n=${#gpus[@]} pids=() s script output extra=()
  if (( external )); then
    script=answer_external.py
    extra=(--evidence-total-char-cap "$EVIDENCE_TOTAL_CHAR_CAP" --evidence-round-char-cap "$EVIDENCE_ROUND_CHAR_CAP")
  else
    script=answer.py
  fi
  for ((s = 0; s < n; s++)); do
    output=$(printf '%s/shard-%02d.jsonl' "$SHARDS" "$s")
    [[ -s "$output" ]] && continue
    CUDA_VISIBLE_DEVICES=${gpus[$s]} MASTER_PORT=$((35000 + s)) VLLM_DP_MASTER_PORT=$((35000 + s)) \
    VLLM_CACHE_ROOT="$CACHE_ROOT/answer-$s/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/answer-$s/torch" \
      "$PYTHON" "$EVAL/$script" "${data_args[@]}" --prompt-variant evidence \
      --bank-root "$BANKS" --ranking-root "$RANKINGS" --model-path "$BASE_MODEL" \
      --manager-variant "$MANAGER_VARIANT" "${extra[@]}" \
      --shard-index "$s" --shard-count "$n" --output "$output" \
      >"$RUN/logs/answer/shard-$s.log" 2>&1 &
    pids+=($!)
  done
  (( ${#pids[@]} )) || return 0
  wait_all "${pids[@]}"
}

stage_merge() {
  "$PYTHON" "$EVAL/merge_answers.py" "${data_args[@]}" --shard-dir "$SHARDS" \
    --expected-shards "${#gpus[@]}" --output "$PREDICTIONS"
}

stage_judge() {
  mkdir -p "$SUMMARIES"
  "$PYTHON" -m benchmark.baselines.judge_bedrock --predictions "$PREDICTIONS" "${data_args[@]}" \
    --summary "$SUMMARIES/summary_lexical.json" --lexical-only >/dev/null
  "$PYTHON" -m benchmark.baselines.judge_bedrock --predictions "$PREDICTIONS" "${data_args[@]}" \
    --summary "$SUMMARIES/summary_llama33.json" --judge-cache "${JUDGE_CACHE:-$RUN/evaluation/judge_cache.jsonl}" \
    --judge-workers "$JUDGE_WORKERS" --aws-region "$AWS_REGION" >/dev/null
}

stage_finalize() {
  "$PYTHON" "$EVAL/finalize.py" --summary "$SUMMARIES/summary_llama33.json" \
    --output "$SUMMARIES/summary_final.json"
}

DATASET="$DATASET" DATA_ROOT="$DATA_ROOT" IMAGE_ROOT="$IMAGE_ROOT" ADAPTER="$ADAPTER" \
BASE_MODEL="$BASE_MODEL" WRITE_ENCODER="$WRITE_ENCODER" GME_MODEL="$GME_MODEL" GPUS="$GPUS" \
MANAGER_INPUT_FORMAT="$MANAGER_INPUT_FORMAT" RECONCILIATION_PACKET="$RECONCILIATION_PACKET" \
EXTERNAL="$external" EVIDENCE_TOTAL_CHAR_CAP="$EVIDENCE_TOTAL_CHAR_CAP" EVIDENCE_ROUND_CHAR_CAP="$EVIDENCE_ROUND_CHAR_CAP" \
  "$PYTHON" - "$RUN/run_config.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

env = os.environ
weights = Path(env["ADAPTER"]) / "adapter_model.safetensors"
config = {key.lower(): env[key] for key in (
    "DATASET", "DATA_ROOT", "IMAGE_ROOT", "ADAPTER", "BASE_MODEL", "WRITE_ENCODER", "GME_MODEL",
    "MANAGER_INPUT_FORMAT", "RECONCILIATION_PACKET", "GPUS")}
config["adapter_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest() if weights.is_file() else None
if env["EXTERNAL"] == "1":
    config["evidence_char_caps"] = {"total": int(env["EVIDENCE_TOTAL_CHAR_CAP"]),
                                    "round": int(env["EVIDENCE_ROUND_CHAR_CAP"])}
Path(sys.argv[1]).write_text(json.dumps(config, indent=2) + "\n")
PY

for stage in $STAGES; do
  echo "[$(date -u +%FT%TZ)] $DATASET: $stage"
  "stage_$stage"
done
