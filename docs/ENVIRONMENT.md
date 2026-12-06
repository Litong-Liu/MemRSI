# Environment

All experiments ran on Linux with Python 3.12, CUDA 12.8, and NVIDIA H200 GPUs.

## Python packages

```bash
python3.12 -m venv .envs/memrsi && source .envs/memrsi/bin/activate
pip install -r requirements/base.txt
```

`requirements/base.txt` pins the versions used for the paper's runs (PyTorch 2.11, Transformers
5.8, vLLM 0.23, PEFT 0.18). It covers bank construction, answering, judging, SFT, and SC-GRPO.
`requirements/teacher.txt` adds the Gemini client needed only to regenerate the SFT teacher data.

### GME overlay

The final retriever, `gme-Qwen2-VL-2B-Instruct`, ships remote code that needs
`transformers<4.52`, while Qwen3.5 needs Transformers 5. GME therefore runs with a small overlay
that is placed first on `PYTHONPATH` only for GME processes (the rank stage of the evaluation and
the GME sidecar of distributed training):

```bash
pip install --no-deps --target .envs/gme-overlay -r requirements/gme.txt
export GME_PYTHONPATH=$PWD/.envs/gme-overlay
```

## Models

Download the models into `models/` (the default location used by the scripts; override with
`MODELS=...` or the per-model variables in [EVALUATION.md](EVALUATION.md)):

| Model | Role | Revision |
|---|---|---|
| `Qwen/Qwen3.5-9B` | manager base, answer agent, reward answerer, proposer | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| `Qwen/Qwen3-VL-Embedding-2B` | write-time retrieval of related memories | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` |
| `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` | final answer-time retrieval | `9cfa6413f704a7c1cf5064d240748e10c876b286` |

```bash
huggingface-cli download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir models/Qwen3.5-9B
huggingface-cli download Qwen/Qwen3-VL-Embedding-2B --revision 9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda --local-dir models/Qwen3-VL-Embedding-2B
huggingface-cli download Alibaba-NLP/gme-Qwen2-VL-2B-Instruct --revision 9cfa6413f704a7c1cf5064d240748e10c876b286 --local-dir models/gme-Qwen2-VL-2B-Instruct
```

The scripts run with `HF_HUB_OFFLINE=1`, so every model must be available locally.

## Judge

The Llama-3.3-70B judge is called through AWS Bedrock Converse
(`us.meta.llama3-3-70b-instruct-v1:0`, region `us-west-2`). Any credentials found by the standard
AWS credential chain work; set `AWS_PROFILE` to pick a named profile. The account needs
`sts:GetCallerIdentity` (the judge resolves the cross-region inference profile to an account ARN)
and `bedrock:InvokeModel` / Converse access to the model.

## Hardware

- Evaluation needs at least two GPUs: one serves the manager while the others build memory banks.
  Ranking and answering then use every listed GPU. The paper's evaluations used one node with
  8 H200 GPUs.
- MemRSI-Warmup SFT ran on one H200; SC-GRPO (E0) ran on three H200s with an Ollama reward
  answerer; the evolution rounds used the distributed setup described in
  [EVOLUTION.md](EVOLUTION.md).
