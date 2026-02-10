## Using RL to Train LLMs to Explain Human Decisions (ICLR 2026)

This repository contains code and (sample) outputs to replicate the paper **“Using Reinforcement Learning to Train Large Language Models to Explain Human Decisions”** (accepted to **ICLR 2026**).

- **OpenReview**: `https://openreview.net/forum?id=coJPBEZ9Te`
- **Paper PDF (in this repo)**: `12179_Using_Reinforcement_Lear.pdf`

### What the paper does (high level)

The paper studies whether we can post-train a pretrained LLM to become a *dual-purpose cognitive model* that:

- **predicts** human choices (quantitatively), and
- produces **interpretable chain-of-thought (CoT) explanations** (qualitatively).

Concretely, it focuses on **human risky choice** using the **Choices13k** dataset (Peterson et al., 2021). It compares three post-training strategies (all with the same LoRA recipe):

- **SFT**: standard supervised fine-tuning to predict aggregated human choice proportions.
- **Centaur-style SFT**: SFT where only the human-response tokens (wrapped with `<< >>`) contribute to the loss.
- **RL (GRPO)**: reinforcement learning using **Group Relative Policy Optimization (GRPO)** with **outcome-based rewards** based on predictive accuracy (plus formatting constraints), to encourage long-form reasoning followed by a final JSON prediction.

### Repo structure (where to look)

- **Training**
  - `risky_choice_centaur_sft.py`: SFT and Centaur-style SFT (LoRA) training on the repo’s prepared SFT CSV.
  - `risky_choice_rl.py`: GRPO training with TRL’s `GRPOTrainer` + YAML config.
  - `risky_choice_rl_lora.py`: an older GRPO training script with hard-coded paths (cluster/offline oriented).
  - `train_sft_models.py`: another SFT trainer script (cluster/offline oriented; expects local HF cache paths).
- **Evaluation / inference**
  - `inference.py`: run generation + scoring; supports evaluating a base model or a directory of checkpoints (LoRA).
  - `configs/grpo_inference_config.yaml`: example inference config (currently set up for checkpoint evaluation / ablations).
- **Dataset prep**
  - `data/`: prepared CSVs used in experiments (train/test splits and curriculum variants).
  - `data_sft.py`: builds SFT and Centaur-style training texts from a CSV into `*_sft.csv`.
- **Analysis**
  - `analyze_result.py`: plots training progression and (optionally) complexity analysis from saved eval results.
  - `thought_extraction.py`: extracts “thought atoms” from model completions and saves `thought_atoms.jsonl`.
  - `cluster_analysis.py`, `cot_analysis.py`, `bias_analysis.py`, etc.: additional analysis scripts used for figures in `results/figures/`.
- **Human evaluation (data + analysis)**
  - `data/human_evaluation/`: exported participant response JSON files from the human study.
  - `analyze_human_evaluation.py`: analysis + plotting for the human study (writes summaries/figures under `results/`).

### Environment setup

This repo is research code: some scripts assume GPU training and/or an HPC-like environment. The most reproducible path is to use the **config-driven scripts** (`risky_choice_rl.py`, `inference.py`) and the **repo-provided CSVs** in `data/`.

Recommended: **Conda** (easy Python management) or **pip + venv** (lightweight). Then install dependencies via `requirements.txt`.

#### Option A: conda (recommended)

```bash
conda create -n rl_human_behavior python=3.10 -y
conda activate rl_human_behavior

# Install PyTorch separately (pick the CUDA/CPU build that matches your machine):
# https://pytorch.org/get-started/locally/

pip install -U pip
pip install -r requirements.txt
```

#### Option B: pip + venv

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -U pip

# Install PyTorch separately (pick the CUDA/CPU build that matches your machine):
# https://pytorch.org/get-started/locally/

pip install -r requirements.txt
```

### Data

This repo includes multiple CSVs under `data/` (e.g. curriculum splits and variants). Many training/eval scripts also support loading datasets directly from the Hugging Face Hub (e.g. `xhb120633/choice_13k`, `xhb120633/c13k-curriculum`).

If you just want to run SFT/Centaur-SFT locally, the repo already includes:

- `data/c13k_curriculum_deduplicate_train_sft.csv` (contains both `sft_text` and `centaur_text`)

### Reproducing the paper: training

#### SFT and Centaur-style SFT (LoRA)

Train with the provided SFT dataset:

```bash
# Standard SFT
python risky_choice_centaur_sft.py --sft_style sft --model_name_or_path Qwen/Qwen2.5-7B-Instruct --output_dir ./outputs/qwen2.5-7b-sft

# Centaur-style SFT (only << >> tokens supervised)
python risky_choice_centaur_sft.py --sft_style centaur --model_name_or_path Qwen/Qwen2.5-7B-Instruct --output_dir ./outputs/qwen2.5-7b-centaur-sft
```

Notes:
- `risky_choice_centaur_sft.py` trains **LoRA adapters** (rank/alpha/dropout aligned with the paper) and saves checkpoints under `output_dir`.
- If you want to regenerate the SFT CSV from a different input CSV, use `data_sft.py` (it writes both `sft_text` and `centaur_text`).

#### GRPO RL (LoRA) — main method in the paper

The GRPO script `risky_choice_rl.py` uses TRL’s config parser and is designed to run from a YAML config.

Run GRPO training:

```bash
python risky_choice_rl.py --config configs/grpo_demo_lora_config.yaml
```

Key config fields to understand (see `configs/grpo_demo_lora_config.yaml`):
- **model**: `model_name_or_path` (e.g. `Qwen/Qwen2.5-7B-Instruct`)
- **dataset**: `dataset_id_or_path` and `split`
- **GRPO generation settings**: `num_generations`, `max_prompt_length`, `max_completion_length`
- **sampling**: `temperature`, `top_p`, `top_k`
- **reward**: implemented in `risky_choice_rl.py` as
  - a **format reward** (encourages exactly one JSON block and delays JSON until later tokens)
  - a **prediction reward** (encourages accurate choice-proportion prediction)

### Reproducing the paper: evaluation / inference

`inference.py` runs generation for a dataset split and writes results to a timestamped directory (JSONL + summary).

Run with a YAML config:

```bash
python inference.py configs/grpo_inference_config.yaml
```

What `inference.py` can do:
- **Evaluate a base model** (no adapter) or
- **Evaluate a directory of checkpoints** (e.g., `checkpoint-200`, `checkpoint-400`, …), writing each checkpoint’s results under:
  - `results/eval_results/<name>/checkpoint_<step>/<timestamp>/`

If you trained LoRA adapters:
- point `inference.checkpoint_model_dir` (or `evaluation.checkpoint_dir`) to your adapter/checkpoint directory
- keep `model.name_or_path` as the backbone model id/path

### Analyses used in the paper

#### Training progression plots

`analyze_result.py` expects results under `./results/eval_results/` and produces summary plots (e.g. MSE progression) into `results/figures/`:

```bash
python analyze_result.py
```

#### Thought atoms extraction (for “reasoning content” analyses)

Extract structured “thought atoms” from completions:

```bash
python thought_extraction.py --results_dir ./results/eval_results/GRPO
```

This writes:
- `./results/eval_results/GRPO/thought_atoms.jsonl`
- plus summary stats and some figures under `results/figures/`

### Human evaluation (data + analysis)

This repo no longer includes the web-app used to run the human evaluation. What remains is:

- **Participant response data** under `data/human_evaluation/` (one JSON per participant/session).
- **Analysis** in `analyze_human_evaluation.py`, which loads those JSONs and produces summary statistics and figures under `results/`.

If you need to recreate the paired-CoT trial file used in the human study, `prepare_human_experiment_dataset.py` writes:
- `./results/eval_results/CoT_human_validation.jsonl`

### Important notes / common gotchas

- **Offline / cluster paths**: some scripts (e.g. `train_sft_models.py`, `risky_choice_rl_lora.py`) assume local HF cache directories like `/scratch/...`. For local replication, prefer `risky_choice_centaur_sft.py`, `risky_choice_rl.py`, and `inference.py`.
- **vLLM**: GRPO configs often set `use_vllm: true` for fast generation. If you do not have vLLM working, set `use_vllm: false` in the YAML.
- **Secrets**: some analysis scripts call external APIs (e.g. `cot_scoring.py`). Do **not** hardcode API keys in code; use environment variables instead.

### How to cite

If you use this repo or the approach in academic work, please cite the paper (accepted to **ICLR 2026**) via the OpenReview entry:

- `https://openreview.net/forum?id=coJPBEZ9Te`

BibTeX (ICLR 2026 / accepted):

```bibtex
@inproceedings{zhu2026using,
  title     = {Using Reinforcement Learning to Train Large Language Models to Explain Human Decisions},
  author    = {Zhu, Jian-Qiao and Xie, Hanbo and Arumugam, Dilip and Wilson, Robert C. and Griffiths, Thomas L.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {Accepted. Preprint available as arXiv:2505.11614}
}
```

BibTeX (arXiv preprint):

```bibtex
@article{zhu2025using,
  title   = {Using Reinforcement Learning to Train Large Language Models to Explain Human Decisions},
  author  = {Zhu, Jian-Qiao and Xie, Hanbo and Arumugam, Dilip and Wilson, Robert C. and Griffiths, Thomas L.},
  journal = {arXiv preprint arXiv:2505.11614},
  year    = {2025}
}
```