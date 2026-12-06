# Memory policy learning

Training produces LoRA adapters on Qwen3.5-9B. The paper's pipeline is: teacher transactions →
MemRSI-Warmup (SFT) → SC-GRPO (E0) → recursive evolution (E1–E4, see [EVOLUTION.md](EVOLUTION.md)).
Commands below run from the repository root with `PYTHONPATH=$PWD:$PWD/benchmark`, the models in
`models/`, and Mem-Gallery in `data/` ([ENVIRONMENT.md](ENVIRONMENT.md), [DATA.md](DATA.md)).

## 1. Teacher transactions

`benchmark/sft_data/sft_qwen2vl7b_gemini_train6_caption_only_v1/` is ready to use. To regenerate
it, the teacher (Gemini 3.1 Pro on Vertex AI; `pip install -r requirements/teacher.txt`, key in
`GEMINI_API_KEY`) writes one transaction per session of six conversations inside the environment,
and every transaction must pass the environment's validator before it is applied:

```bash
export PYTHONPATH=$GME_PYTHONPATH:$PWD:$PWD/benchmark MEMENGINE_GME_PATH=models/gme-Qwen2-VL-2B-Instruct
OUT=benchmark/expert_trajectories/gemini31pro_train6
python benchmark/train_memr1/generate_expert_trajectories.py \
  --dialogues AI_Robotics_Automation_Future_Tech,Academic_Animal_Pet_Research_Life,Architecture_Art_Culture_Exhibition_Technology,Dog_Behavior_Research_Academic_Life,Home_Repair_Maintenance_Cleaning,Fashion_Personal_Care_Lifestyle_Shopping \
  --out-dir $OUT --model gemini-3.1-pro-preview --provider gemini_vertex \
  --sample-family natural --granularity session --retrieval-mode original_gme --related-topk 10 \
  --reasoning-effort high --max-tokens 25000 --validation-retries 2 --invalid-policy fail
python benchmark/train_memr1/validate_expert_trajectories.py --trajectory-dir $OUT \
  --retrieval-mode original_gme --out $OUT/_validation_report.json
python benchmark/train_memr1/convert_trajectories_to_sft.py --trajectory-dir $OUT \
  --out-dir benchmark/sft_data/my_sft_data --tokenizer Qwen/Qwen2-VL-7B-Instruct \
  --max-prompt-length 16384 --max-completion-length 8192 \
  --val-dialogue Fashion_Personal_Care_Lifestyle_Shopping --mixture-policy report
```

The teacher's related-memory retrieval uses GME, hence the GME overlay on `PYTHONPATH`.

## 2. MemRSI-Warmup (SFT)

```bash
python benchmark/train_memr1/train_manager_sft_qwen3_5.py \
  --train-file benchmark/sft_data/sft_qwen2vl7b_gemini_train6_caption_only_v1/train.jsonl \
  --val-file benchmark/sft_data/sft_qwen2vl7b_gemini_train6_caption_only_v1/val.jsonl \
  --model-name-or-path models/Qwen3.5-9B --output-dir checkpoints/sft \
  --epochs 3 --lr 5e-5 --per-device-batch-size 1 --grad-accum 2 --max-total-length 32768 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --bf16 --gradient-checkpointing
```

Loss is computed on the completion only. With the defaults (cosine schedule, 3% warmup, no weight
decay, seed 0) this is 105 optimizer steps on one H200 (about 45 minutes).

## 3. SC-GRPO (E0)

All G = 8 rollouts of a session start from the same prefix bank, which the current policy builds
greedily over the earlier sessions and refreshes every epoch. Each rollout's transaction is applied
to a private copy of that bank, and the frozen reader answers the session's questions from the
result. The reward is 0.85 × micro F1 + 0.15 × per-category F1, minus penalties for truncation,
duplicates, a missing EOS, length, references to images that do not exist, and missing answer
entities. Advantages are normalized within the group and applied to every token of the
transaction; an invalid transaction (recovered by the executor as plain `ADD`s) cannot receive a
positive advantage. KL to the reference adapter uses the k3 estimator.

The reward answerer is Qwen3.5-9B served by [Ollama](https://ollama.com) (`qwen3.5:9b`, thinking
off, 256 output tokens, temperature 0). Start it on its own GPU:

```bash
CUDA_VISIBLE_DEVICES=2 OLLAMA_HOST=127.0.0.1:11434 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 \
  OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 ollama serve &
ollama pull qwen3.5:9b
```

Then train on the remaining GPUs (the policy is placed with `device_map=auto`):

```bash
export CUDA_VISIBLE_DEVICES=0,1 MEMENGINE_ENCODER=qwen3vl_emb \
  MEMENGINE_QWEN3VL_EMB_PATH=models/Qwen3-VL-Embedding-2B HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python benchmark/train_memr1/train_manager_grpo_episodes.py \
  --episodes_jsonl benchmark/episodes/episodes_train15_grpo_session.jsonl \
  --model_name_or_path models/Qwen3.5-9B --policy_arch qwen3_5 \
  --lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj \
  --init_adapter_path checkpoints/sft --ref_adapter_path checkpoints/sft --output_dir checkpoints/sc_grpo \
  --granularity session --prefix_policy greedy_manager --prefix_refresh epoch \
  --num_generations 8 --num_train_epochs 2 --episodes_per_step 8 --learning_rate 1e-5 --beta 0.03 \
  --reward_form additive_behavior --length_penalty 0.05 --truncation_penalty 0.1 --duplicate_penalty 0.1 \
  --no_eos_penalty 0.05 --phantom_image_penalty 0.2 --wording_penalty 0.1 --name_targets_source gold \
  --category_balance_weight 0.15 --validity_penalty 0.1 --loop_guard_dup_stop 2 --loop_guard_op_cap 48 \
  --max_prompt_length 24576 --max_new_tokens 8192 --temperature 1.0 --top_p 1.0 --save_steps 2 \
  --answerer_backend ollama --answerer_model_name qwen3.5:9b --answerer_base_url http://127.0.0.1:11434 \
  --answerer_think off --answerer_num_ctx 32768
```

Memory text in the manager prompt is truncated with the `Qwen/Qwen2.5-7B-Instruct` tokenizer
(`--truncation_tokenizer`), which must be in the local Hugging Face cache. Several Python defaults
of the trainer differ from these values (for example `--reward_form`,
`--learning_rate`, and `--policy_arch`), so pass every flag shown. The released E0 adapter is the
result of 64 optimizer steps (about 512 episodes) from the SFT adapter, trained in three
consecutive runs; each run resumed from the previous checkpoint, which also served as its KL
reference.

| Setting | Value |
|---|---|
| LoRA | r 16, alpha 32, dropout 0.05, all attention, MLP, and linear-attention projections |
| Group size / groups per update | 8 / 8 |
| Optimizer | AdamW, lr 1e-5 constant, gradient-norm clip 1.0, one update per batch of rollouts |
| KL | beta 0.03 (k3), reference = initial adapter of the run |
| Manager generation | temperature 1.0, top-p 1.0, 8,192 new tokens, prompts over 24,576 tokens skipped |
| Episodes | 181 sessions from 15 conversations, 1,091 questions |
