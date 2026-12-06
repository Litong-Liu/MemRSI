<div align="center">

<h1>🧠 MemRSI</h1>

<h3>Learning Self-Improving Memory Agents via Recursive Policy–Harness Evolution</h3>

<p>
  <a href="https://arxiv.org/abs/2611.36706"><img src="https://img.shields.io/badge/📃%20arXiv-2611.36706-b31b1b.svg" alt="arXiv"></a>
  <a href="https://litong-liu.github.io/MemRSI/"><img src="https://img.shields.io/badge/🌐%20Project-Page-4C7EF3.svg" alt="Project page"></a>
  <a href="https://huggingface.co/papers/2611.36706"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Paper-yellow" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white" alt="Python 3.12">
</p>

<p>
  <b>AI memory that evolves its own training harness.</b><br>
  A memory manager learns to write a multimodal memory bank, then reads its own failures,
  rewrites the harness it is trained in, and keeps the change only when it remembers better.
</p>

<img src="assets/fig1-fixed-vs-memrsi.webp" alt="Fixed-harness RL versus MemRSI" width="100%">

</div>

---

## 📰 News

- **2026-12** 🎉 Code, training data, and the full audit trail of the 9B evolution run are released.
- **2026-11** 📄 The paper is on [arXiv](https://arxiv.org/abs/2611.36706).

---

## ✨ What is MemRSI?

Most memory agents are trained inside a harness that is fixed in advance: a hand-written memory schema,
fixed rewards and credit rules, a fixed rollout unit. When the agent keeps failing in the same way,
nothing in the loop can change. **MemRSI** closes this loop. A memory *manager* reads each conversation
session (dialogue and images) and writes operations into a persistent memory bank; a frozen retriever
and answer agent later answer questions from that bank. MemRSI trains the manager, and then lets the
manager revise its own training harness.

<div align="center">
<img src="assets/fig3-overview.webp" alt="Overview of MemRSI" width="100%">
</div>

MemRSI has three parts:

| | Component | What it does |
|---|---|---|
| 🗄️ | **Memory Environment** (MemRSI-Env) | A multimodal memory bank with three layers: **State** (what is true now), **History** (what changed, when), and **Records** (what was observed). The manager writes one transaction of `ADD` / `UPDATE` / `DELETE` / `NOOP` operations per session; a deterministic executor validates and applies it. Every entry keeps links to its source rounds, images, and the operations that produced it, so answers can be traced back to decisions. |
| 🎯 | **Memory Policy Learning** | SFT on teacher transactions generated inside the environment (**MemRSI-Warmup**), followed by **State-Conditioned GRPO (SC-GRPO)**: all rollouts for a session start from the same historical memory state and are scored by how well the frozen reader answers the questions that session supports. |
| 🔁 | **Recursive Policy–Harness Evolution** | The trained manager reads a diagnostic report of its own failures, proposes one revision to its harness (memory environment, learning signals, or optimization), trains under the revision for a fixed budget, and keeps it only if validation memory quality improves. The four retained revisions in the paper redistribute credit within a transaction using executor replay. |

<details>
<summary><b>How a training rollout works</b> (Figure 2 of the paper)</summary>
<br>
<div align="center">
<img src="assets/fig2-memory-environment.webp" alt="Memory environment and SC-GRPO" width="100%">
</div>
<br>
The manager writes one transaction per session to the memory bank. SC-GRPO samples several transactions
for the same session from a shared memory state; each is applied to a private copy of the bank, the frozen
answer agent answers the session's held-out questions from the result, and the answer reward, the optional
image reward, and a format term form the group-normalized advantage.
</details>

---

## 📊 Results

Judge score (Llama-3.3-70B, %) on the three main benchmarks. All controlled methods share the same frozen
Qwen3.5-9B answer agent and GME retriever; only the memory manager differs.

| Method | Mem-Gallery | MemEyes | LoCoMo |
|---|---:|---:|---:|
| MemRSI-Env (no post-training) | 83.8 | 64.6 | 68.8 |
| MemRSI-Warmup (SFT) | 83.2 | 68.1 | 71.3 |
| **MemRSI** | **88.0** | **70.6** | **74.0** |

Every retained evolution round improved the frontier on the identical 426-question Mem-Gallery protocol:
E0 85.6 → E1 85.9 → E2 87.0 → E3 87.2 → **E4 88.0**. See the paper for baselines, transfer to five more
benchmarks, other backbones, and ablations; [`evolution/records/`](evolution/records/) holds the proposal,
training config, diagnostics, and accept/reject decision of every round.

---

## 🚀 Quick start

### 1. Environment

```bash
python3.12 -m venv .envs/memrsi && source .envs/memrsi/bin/activate
pip install -r requirements/base.txt
pip install --no-deps --target .envs/gme-overlay -r requirements/gme.txt   # GME retriever overlay
export GME_PYTHONPATH=$PWD/.envs/gme-overlay
```

The paper's runs used Python 3.12, CUDA 12.8, and H200 GPUs. [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md)
explains the GME overlay and the judge's AWS Bedrock access.

### 2. Data and models

```bash
python download_data.py          # Mem-Gallery -> data/
```

Download `Qwen/Qwen3.5-9B`, `Qwen/Qwen3-VL-Embedding-2B`, and `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`
into `models/` (exact revisions in [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md)). The other benchmarks
(MemEyes, LoCoMo, MemLens, LongMemEval, LongMemEval-V2, PersonaMem) are converted from their sources with
one command each, see [`docs/DATA.md`](docs/DATA.md).

### 3. Evaluate a manager

```bash
bash evaluation/run_eval.sh memgallery /path/to/adapter runs/memgallery
```

One command builds a memory bank per test conversation with the manager served by vLLM, ranks the records
with GME, answers every question with Qwen3.5-9B, and scores the answers with Llama-3.3-70B. Every stage
resumes from existing outputs. `DATASET` can be any of the eight benchmarks;
[`docs/EVALUATION.md`](docs/EVALUATION.md) describes each stage and its settings.

### 4. Train

| Stage | Command | Guide |
|---|---|---|
| MemRSI-Warmup (SFT) | `python benchmark/train_memr1/train_manager_sft_qwen3_5.py ...` | [`docs/TRAINING.md`](docs/TRAINING.md) |
| SC-GRPO (E0) | `python benchmark/train_memr1/train_manager_grpo_episodes.py --credit_assignment session ...` | [`docs/TRAINING.md`](docs/TRAINING.md) |
| Evolution rounds (E1–E4) | same trainer with the round's `--credit_assignment`; proposals via `evolution/run_proposer.py` | [`docs/EVOLUTION.md`](docs/EVOLUTION.md) |

The SFT data and the SC-GRPO episodes ship with the repository, so SFT and E0 can be reproduced without
regenerating anything.

### 5. Tests

```bash
CUDA_VISIBLE_DEVICES= python -m pytest benchmark evaluation
```

The unit tests run on CPU and cover the executor, the evaluation library, the read path, the SC-GRPO
trainer, and the credit routers.

---

## 🤖 Checkpoints

The released managers are LoRA adapters (r = 16, alpha = 32) on Qwen3.5-9B. They will be published on
Hugging Face shortly; this section will then list the download links for MemRSI-Warmup, E0, MemRSI (E4),
and the 27B manager.

---

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| [`benchmark/memengine/`](benchmark/memengine/) | MemRSI-Env, built on Mem-Gallery's MemEngine. `operation/memory_manager.py` holds the record schema, manager prompt assembly, transaction parser and validator, and the deterministic executor; `operation/MemoryR1Store.py` runs the manager during bank construction. |
| [`benchmark/run/run_bench.py`](benchmark/run/run_bench.py) | Builds the memory bank of one conversation with a served manager. |
| [`benchmark/train_memr1/`](benchmark/train_memr1/) | Teacher data generation, SFT, SC-GRPO and the evolved credit routers (`train_manager_grpo_episodes.py`, `loao_action_credit.py`, `action_counterfactuals.py`, `action_difference_rewards.py`), the reward-scorer and GME services used for distributed training, and the external-benchmark converters. |
| [`benchmark/baselines/`](benchmark/baselines/) | Evaluation library: benchmark split registry and audits, the frozen Qwen3.5-9B answer backend, lexical metrics, and the Llama-3.3 judge. |
| [`benchmark/episodes/`](benchmark/episodes/), [`benchmark/sft_data/`](benchmark/sft_data/), [`benchmark/splits/`](benchmark/splits/) | Training data: SC-GRPO and evolution episodes, MemRSI-Warmup SFT data, and the conversation orders they were built from. |
| [`evaluation/`](evaluation/) | End-to-end evaluation: build banks, rank, answer, judge. |
| [`evolution/`](evolution/) | Proposer driver and the records of the 9B evolution run. |
| [`experiment_configs/`](experiment_configs/) | The frozen manager, retrieval, answer, and judge setting. |
| [`docs/`](docs/) | Guides for the environment, data, training, evolution, and evaluation. |

---

## 📝 Citation

```bibtex
@article{liu2026memrsi,
  title   = {MemRSI: Learning Self-Improving Memory Agents via Recursive Policy--Harness Evolution},
  author  = {Liu, Litong and Wei, Tianxin and Bei, Yuanchen and Cheng, Sikai and Ning, Xuying and
             Li, Zihao and Liu, Zhining and Zou, Jiaru and Wang, Haonan and Yue, Zhenrui and
             Fu, Dongqi and Sun, Jianhui and Ma, Haixu and Zhang, Yao and Wang, Qifei and Li, Ruiyi and
             Li, Serena and Fan, Xiangjun and Peng, Bo and Li, Weiwei and Zhang, Lizhu},
  journal = {arXiv preprint arXiv:2611.36706},
  year    = {2026}
}
```

---

## 🙏 Acknowledgements

The memory engine and benchmark harness build on
[Mem-Gallery](https://github.com/YuanchenBei/Mem-Gallery) (MIT License, Yuanchen Bei). We also evaluate on
[MemEyes](https://huggingface.co/datasets/MemEyeBench/MemEye), [LoCoMo](https://github.com/snap-research/locomo),
[MemLens](https://huggingface.co/datasets/xiyuRenBill/MEMLENS), [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned),
[LongMemEval-V2](https://huggingface.co/datasets/xiaowu0162/longmemeval-v2), and
[PersonaMem](https://huggingface.co/datasets/bowen-upenn/PersonaMem); thanks to their authors.
