#!/bin/bash
#SBATCH --job-name=thought_extraction
#SBATCH --output=thought_extraction_%j.out
#SBATCH --error=thought_extraction_%j.err
#SBATCH --account=gts-rwilson337
#SBATCH --nodes=1
#SBATCH --partition=cpu-large                   # Partition name
#SBATCH --cpus-per-task=8                        # Number of CPU cores per task
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --tmp=50G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hanboxie1997@gatech.edu

# Load Anaconda and activate environment
module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning

# Project/work directory
cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning

# Use non-interactive backend for plotting
export MPLBACKEND=Agg

# If you need HF cache for any reason (generally not required here)
export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache

# Results directory containing checkpoint_<step>/<timestamp>/detailed_results.jsonl
RESULTS_DIR="./results/eval_results/complexity_aversion"

python thought_extraction.py --results_dir "${RESULTS_DIR}"


