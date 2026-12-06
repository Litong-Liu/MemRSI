# Data

## Mem-Gallery

```bash
python download_data.py
```

downloads [Mem-Gallery](https://huggingface.co/datasets/Ethan-Bei/Mem-Gallery) (MIT) at the
revision used in the paper into `data/dialog/*.json` and `data/image/<conversation>/`. Its 20
conversations are used as follows:

| Role | Conversations |
|---|---|
| Test (426 QAs) | `Parenting_Commuting_Hobbies_Travel_Gear`, `Python_Botany_AI_Student_Life`, `Real_Estate_Home_Decor_DIY_Lifestyle`, `Technology_Ethics_Future_Society` |
| Development / SFT validation | `Fashion_Personal_Care_Lifestyle_Shopping` |
| SC-GRPO and evolution training | the remaining 15 conversations |

The test split is declared, with its exact counts, in `benchmark/baselines/datasets.py`; every
evaluation step audits the data against it.

## Training data in this repository

| File | Rows | Contents |
|---|---:|---|
| `benchmark/sft_data/sft_qwen2vl7b_gemini_train6_caption_only_v1/{train,val}.jsonl` | 69 / 9 | MemRSI-Warmup SFT data: one `{prompt, completion}` pair per session. Completions are Gemini 3.1 Pro transactions audited by the environment's validator; images appear as captions. `train` covers five training conversations, `val` is the Fashion conversation. `_sft_manifest.json` records how the split was built. |
| `benchmark/episodes/episodes_train15_grpo_session.jsonl` | 181 | SC-GRPO episodes: one session of the 15 training conversations per row, with the questions (1,091 in total) that the session completes. Questions are scored for the reward and never shown to the manager. |
| `benchmark/episodes/episodes_train15_grpo_session_hierarchical_v1.jsonl` | 181 | The same sessions with additional retention questions, used by the evolution rounds. |
| `benchmark/splits/file_order_train15_grpo.jsonl`, `file_order_dev_fashion.jsonl` | 1,224 / 61 | Per-QA conversation orders from which the episodes are built (`build_manager_episodes.py`). |

Image paths inside these files are relative to the repository root (`data/image/...`), so they
resolve once Mem-Gallery has been downloaded.

## Other benchmarks

`benchmark/train_memr1/convert_external_benchmarks.py` converts each benchmark into the
Mem-Gallery schema under `benchmark/data_ext/<benchmark>/` (`dialog/`, `image/`, `all_qa.jsonl`,
`data_names.txt`, `CONVERSION_REPORT.json`). The converted dialogues are not redistributed here;
convert them from these sources:

| Benchmark | Source (revision) | `--src` should contain | Command |
|---|---|---|---|
| MemEyes | HF `MemEyeBench/MemEye` (`f139f89`) | the dataset snapshot (`data/dialog/`, `data/image/`) | `convert_external_benchmarks.py memeye --src <dir>` |
| LoCoMo | GitHub `snap-research/locomo` (`3eb6f2c`) | `repo/` (the git checkout) and `image_manifest.json` (crawled images, see below) | `convert_external_benchmarks.py locomo --src <dir>` |
| MemLens | HF `xiyuRenBill/MEMLENS` (`afa101a`) | `dataset_32k.json`, `agent_subset_195.json`, and `release_images/` (extracted from `release_images.tar.gz`) | `convert_external_benchmarks.py memlens --src <dir>` |
| LongMemEval | HF `xiaowu0162/longmemeval-cleaned` (`98d7416c24c7`) | `longmemeval_s_cleaned.json` | `convert_external_benchmarks.py longmemeval --src <dir>` |
| LongMemEval-V2 Web / Enterprise | HF `xiaowu0162/longmemeval-v2` (`f152293e2355`) | `questions.jsonl`, `trajectories.jsonl`, `haystacks/lme_v2_small.json`, and the screenshots, as prepared by the dataset's own scripts | `convert_external_benchmarks.py longmemevalv2 --lmev2-domain web --src <dir> --out benchmark/data_ext/longmemevalv2_web` (likewise `enterprise`) |
| PersonaMem | HF `bowen-upenn/PersonaMem` (`a8076d5608c9`) | `questions_32k.csv`, `shared_contexts_32k.jsonl` | `convert_external_benchmarks.py personamem --src <dir>` |

Afterwards, `python benchmark/train_memr1/validate_ext_dialogs.py benchmark/data_ext/<benchmark>`
checks a converted tree. For LongMemEval-V2, `materialize_converted_images.py` replaces image
symlinks with real files.

The test splits used in the paper are LoCoMo `conv-26, 30, 41, 43, 48, 49` (1,174 QAs, including
the adversarial questions whose gold answer is "Not mentioned."), the four MemEyes tasks listed in
`benchmark/baselines/datasets.py` (206 questions; each multiple-choice question appears in its four
option rotations plus an open-ended twin, 1,030 rows), the 195-question MemLens agent subset, and
the full converted LongMemEval, LongMemEval-V2 small, and PersonaMem 32k splits.
`benchmark/baselines/datasets.py` declares the expected per-conversation counts of each split
(for MemLens via `benchmark/baselines/memlens_conversion_report.json`), so a conversion that
differs from the paper's fails the audit at load time.

### LoCoMo images

LoCoMo ships image URLs rather than images. The converter takes the crawled images from
`image_manifest.json` (rows with `sample_id`, `dia_id`, `idx`, and a local `path`) and falls back to
the BLIP caption for images that could not be fetched. Images of the test conversations can then be
re-fetched into the converted paths with

```bash
python benchmark/baselines/recover_locomo_images.py --source-json <locomo>/repo/data/locomo10.json \
  --converted-root benchmark/data_ext/locomo --output-image-root benchmark/data_ext/locomo/image \
  --manifest runs/locomo_image_manifest_test.json --test-only
```

The manifest records which images were recovered; images that could not be fetched are read as
captions. `benchmark/baselines/locomo_image_manifest_test.json` is the manifest of the paper's run
(439 of 460 test images recovered) and the default used by `evaluation/run_eval.sh`; pass your own
with `LOCOMO_IMAGE_MANIFEST=...` if your recovery differs.
`benchmark/baselines/locomo_dead_images_test.json` lists the 41 test images that were already
missing from the original crawl.
