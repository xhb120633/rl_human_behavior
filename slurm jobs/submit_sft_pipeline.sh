#!/bin/bash
#SBATCH --job-name=llm_sft_pipeline             # Job name
#SBATCH --output=llm_sft_pipeline_%j.out        # Standard output log
#SBATCH --error=llm_sft_pipeline_%j.err         # Standard error log
#SBATCH --account=gts-rwilson337                # Account name
#SBATCH --nodes=1                               # Number of nodes
#SBATCH --gres=gpu:H200:1                       # GPUs
#SBATCH --mem-per-gpu=64G                       # Memory per GPU
#SBATCH --cpus-per-task=8                       # CPU cores
#SBATCH --time=12:00:00                         # Time limit
#SBATCH --tmp=120G                              # Local scratch
#SBATCH --mail-type=BEGIN,END,FAIL              # Email notifications
#SBATCH --mail-user=hanboxie1997@gatech.edu

# Load Anaconda and activate environment
module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning

# Project/work directory
cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning
PROJECT_DIR=/storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning

# Hugging Face cache location
export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"
# Optional: set HF_TOKEN in your environment before sbatch if using gated/private models
# export HF_TOKEN="..."

# -------- Parameters you may want to tweak --------
# Model/tokenizer (can be a local path or HF id)
# Note: Qwen 2.5 repo id uses this exact capitalization and naming:
# https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-7B-Instruct}"
# Optional: set a local cache path here instead of HF id if repo is gated
# MODEL_NAME_OR_PATH="/storage/coda1/p-rwilson337/0/hxie88/hf_cache/models--qwen--Qwen-2.5-7B-Instruct/snapshots/<hash>"

# Input/Output CSVs for SFT data generation (data_sft.py defaults align to these)
INPUT_CSV="data/c13k_curriculum_deduplicate_train.csv"
OUTPUT_CSV="data/c13k_curriculum_deduplicate_train_sft.csv"
# SFT training style: 'sft' to use train_sft_models.py, 'centaur' to use risky_choice_centaur_sft.py
SFT_STYLE="${SFT_STYLE:-centaur}"
# Local-only loading and optional HF token (if using gated/private repo)
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-false}"
# export HF_TOKEN="<your_token>"  # Or set in your shell before sbatch
# --------------------------------------------------

# Resolve local snapshot path if offline and given an HF id (org/repo)
RESOLVED_MODEL_PATH="${MODEL_NAME_OR_PATH}"
if [ "${LOCAL_FILES_ONLY}" = "true" ] && [ ! -d "${MODEL_NAME_OR_PATH}" ]; then
  ORG_PART="$(echo "${MODEL_NAME_OR_PATH}" | cut -d'/' -f1)"
  REPO_PART="$(echo "${MODEL_NAME_OR_PATH}" | cut -d'/' -f2)"
  CANDIDATE_DIR="${HF_HOME}/models--${ORG_PART}--${REPO_PART}"
  if [ -d "${CANDIDATE_DIR}/snapshots" ]; then
    LATEST_SNAPSHOT="$(ls -1dt ${CANDIDATE_DIR}/snapshots/* 2>/dev/null | head -n1)"
    if [ -d "${LATEST_SNAPSHOT}" ]; then
      RESOLVED_MODEL_PATH="${LATEST_SNAPSHOT}"
      echo "Resolved local model snapshot: ${RESOLVED_MODEL_PATH}"
    else
      echo "WARNING: No local snapshots found under ${CANDIDATE_DIR}/snapshots."
    fi
  else
    echo "WARNING: Local cache not found at ${CANDIDATE_DIR}. Set MODEL_NAME_OR_PATH to a local path or set LOCAL_FILES_ONLY=false with HF_TOKEN."
  fi
fi

echo "=== Step 1: Generating SFT data with data_sft.py ==="
# Ensure script exists
if [ ! -f "${PROJECT_DIR}/data_sft.py" ]; then
  echo "ERROR: ${PROJECT_DIR}/data_sft.py not found."
  exit 1
fi
srun python "${PROJECT_DIR}/data_sft.py" \
  --model_name_or_path "${RESOLVED_MODEL_PATH}" \
  --tokenizer_name_or_path "${RESOLVED_MODEL_PATH}" \
  --input_csv "${INPUT_CSV}" \
  --output_csv "${OUTPUT_CSV}" \
  --local_files_only "${LOCAL_FILES_ONLY}" \
  --hf_token "${HF_TOKEN}"

echo "=== Step 2: Fine-tuning (${SFT_STYLE}) ==="
if [ ! -f "${PROJECT_DIR}/risky_choice_centaur_sft.py" ]; then
  echo "ERROR: ${PROJECT_DIR}/risky_choice_centaur_sft.py not found."
  exit 1
fi
SRUN_STYLE_ARG="--sft_style ${SFT_STYLE}"
srun python "${PROJECT_DIR}/risky_choice_centaur_sft.py" \
  ${SRUN_STYLE_ARG} \
  --model_name_or_path "${RESOLVED_MODEL_PATH}" \
  --local_files_only "${LOCAL_FILES_ONLY}" \
  --hf_token "${HF_TOKEN}"

echo "=== SFT pipeline completed ==="


