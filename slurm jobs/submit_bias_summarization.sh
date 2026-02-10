#!/bin/bash
#SBATCH --job-name=bias_summarization
#SBATCH --output=bias_summarization_%j.out
#SBATCH --error=bias_summarization_%j.err
#SBATCH --account=gts-rwilson337-postpaid
#SBATCH --nodes=1
#SBATCH --partition=cpu-large
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --tmp=100G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hanboxie1997@gatech.edu

# Load environment
module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning

# Project directory
cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning

# Optional caches
export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache
export MPLBACKEND=Agg

# OpenAI API key for this run
# Set this in your shell (or SLURM environment) before `sbatch`:
#   export OPENAI_API_KEY="..."
if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "ERROR: OPENAI_API_KEY is not set. Please export it before submitting the job." >&2
  exit 1
fi

# Results directory containing extracted thought atoms for complexity aversion
RESULTS_DIR="./results/eval_results/complexity_aversion"

echo "Bias summarization starting for ${RESULTS_DIR} ..." >&2
python -u bias_summarization.py --results_dir "${RESULTS_DIR}" --max_workers 24


