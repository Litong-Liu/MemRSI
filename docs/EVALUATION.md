# Evaluation

Every manager is evaluated with the same frozen read path: the manager builds one memory bank per
test conversation, GME retrieves the top-10 memory units for each question, Qwen3.5-9B answers with
the retrieved units and their source rounds, and Llama-3.3-70B judges the answer.

```bash
export GME_PYTHONPATH=$PWD/.envs/gme-overlay
bash evaluation/run_eval.sh DATASET ADAPTER_DIR RUN_DIR
```

`DATASET` is `memgallery`, `memeye`, `locomo`, `memlens`, `longmemeval`, `longmemevalv2_web`,
`longmemevalv2_enterprise`, or `personamem`. Every stage skips outputs that already exist, so an
interrupted run resumes with the same command.

## Stages

| Stage | Script | What it does |
|---|---|---|
| `bank` | `benchmark/run/run_bench.py` | Serves Qwen3.5-9B with the adapter through vLLM on the first GPU and builds the bank of each test conversation on the other GPUs. The manager writes one transaction per session (greedy, thinking off, JSON-object constrained decoding; by default a raw completion prompt without a chat template, see `MANAGER_INPUT_FORMAT`), with related memories retrieved by Qwen3-VL-Embedding-2B. `evaluation/bank_only_answer_stub.py` stands in for the answer backend, which bank construction never calls. |
| `rank` | `evaluation/rank.py` | Embeds every record (text and first image) and every question with GME and keeps the cosine top-10. For MemEyes it keeps the top-30 records and groups them into the top-10 source rounds. |
| `answer` | `evaluation/answer.py`, `evaluation/answer_external.py` | Answers each question with Qwen3.5-9B (BF16, thinking on with medium effort, 32,768-token context, 4,096 output tokens, greedy, seed 42; an empty or truncated answer is retried once without thinking and 256 tokens). The prompt lists the top-10 units with their images, then the original conversation rounds they cite, deduplicated and in chronological order. `answer_external.py`, used for the five transfer benchmarks, caps memory text at 24,000 characters (4,000 per unit) and source rounds at `EVIDENCE_TOTAL_CHAR_CAP` / `EVIDENCE_ROUND_CHAR_CAP` characters (12,000 / 2,000; 0 disables a cap). QAs are sharded over the GPUs by a stable hash. |
| `merge` | `evaluation/merge_answers.py` | Merges the shards and checks that every test question is answered exactly once. |
| `judge` | `python -m benchmark.baselines.judge_bedrock` | Computes token F1 and exact match, then scores each answer with Llama-3.3-70B on Bedrock (temperature 0, rubric `benchmark/memengine/evaluate/llm_judge.txt`, scores 0 / 0.25 / 0.5 / 0.75 / 1). Verdicts are cached in `RUN_DIR/evaluation/judge_cache.jsonl`. |
| `finalize` | `evaluation/finalize.py` | Adds the rounded accuracy (fraction of scores ≥ 0.5) and prints the headline metrics. |

`evaluation/answer_plain.py` answers from the retrieved memory text and images alone, without
source rounds; the paper's baseline rows were answered this way. `experiment_configs/default_manager_answer_setting_v1.json`
records the complete frozen setting.

## Outputs

```text
RUN_DIR/
  run_config.json                       models, adapter SHA-256, data roots, settings
  banks/<dataset>/MemoryR1MMMemory/     <conversation>_memory_bank.json
  manager_logs/<dataset>/               raw manager outputs and executed operations per session
  rankings/<dataset>/                   <conversation>.json
  answers/<dataset>/predictions.jsonl   one row per question
  evaluation/<dataset>/summary_final.json
  logs/
```

`summary_final.json` reports `judge_mean` (the paper's main metric), `judge_rounded_ge_0_5`,
`token_f1`, and `exact_match` overall and per category; for MemEyes and PersonaMem it also reports
`choice_letter_accuracy` over the multiple-choice rows.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `MODELS` | `models` | directory with the three models below |
| `BASE_MODEL`, `WRITE_ENCODER`, `GME_MODEL` | `$MODELS/Qwen3.5-9B`, `$MODELS/Qwen3-VL-Embedding-2B`, `$MODELS/gme-Qwen2-VL-2B-Instruct` | model directories |
| `GME_PYTHONPATH` | required for `rank` | the GME overlay ([ENVIRONMENT.md](ENVIRONMENT.md)) |
| `GPUS` | all visible GPUs | comma-separated GPU indices, at least two |
| `DATA_ROOT`, `IMAGE_ROOT` | `data` for Mem-Gallery, `benchmark/data_ext/<dataset>` otherwise; `$DATA_ROOT/image` | benchmark location |
| `LOCOMO_IMAGE_MANIFEST` | `benchmark/baselines/locomo_image_manifest_test.json` | LoCoMo image-recovery manifest ([DATA.md](DATA.md)) |
| `MANAGER_INPUT_FORMAT` | `legacy_raw_v0` | manager prompt format; the 27B manager uses `baseline_chat_v1` |
| `RECONCILIATION_PACKET` | `related_v1` | read-only view of related memories added to the manager prompt during evolution; set to `off` for E0 and earlier managers, which were trained without it |
| `MANAGER_VARIANT` | adapter directory name | label recorded in the method name |
| `STAGES` | `bank rank answer merge judge finalize` | stages to run |
| `BANK_SHARD` | `0/1` | `i/n` builds only every n-th conversation starting at i, so several nodes sharing `RUN_DIR` can split the bank stage (useful for LongMemEval's 500 conversations); run the later stages once afterwards |
| `EVIDENCE_TOTAL_CHAR_CAP`, `EVIDENCE_ROUND_CHAR_CAP` | 12000, 2000 | source-round caps for the transfer benchmarks |
| `JUDGE_WORKERS`, `JUDGE_CACHE`, `AWS_REGION` | 2, `RUN_DIR/evaluation/judge_cache.jsonl`, `us-west-2` | judge settings; credentials come from the AWS credential chain (`AWS_PROFILE`) |
| `PYTHON`, `VLLM`, `PORT` | `python`, `vllm`, 18000 | executables and the manager port (the stub uses `PORT + 1`) |
| `CACHE_ROOT` | `$TMPDIR/memrsi-cache-<uid>` | per-engine vLLM and TorchInductor compile caches |

The paper's numbers were produced with 8 GPUs; shard boundaries depend on the GPU count.

## Running a stage by hand

Each script has `--help`. For example, ranking two banks on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$GME_PYTHONPATH:$PWD:$PWD/benchmark python evaluation/rank.py \
  --dataset memgallery --data-root data --image-root data/image \
  --bank runs/memgallery/banks/memgallery/MemoryR1MMMemory/Python_Botany_AI_Student_Life_memory_bank.json \
  --bank runs/memgallery/banks/memgallery/MemoryR1MMMemory/Technology_Ethics_Future_Society_memory_bank.json \
  --model-path models/gme-Qwen2-VL-2B-Instruct --output-dir runs/memgallery/rankings/memgallery
```
