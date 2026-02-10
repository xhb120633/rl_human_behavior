#!/bin/bash
#SBATCH --job-name=bias_analysis
#SBATCH --output=bias_analysis_%j.out
#SBATCH --error=bias_analysis_%j.err
#SBATCH --account=gts-rwilson337-postpaid
#SBATCH --nodes=1
#SBATCH --partition=cpu-small
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --tmp=50G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hanboxie1997@gatech.edu

module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning

cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning

export MPLBACKEND=Agg
export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache

RESULTS_DIR="./results/eval_results/complexity_aversion"

echo "Running bias_analysis on ${RESULTS_DIR} ..."
python -u bias_analysis.py --results_dir "${RESULTS_DIR}" --total_epochs 3 --top_k 8


