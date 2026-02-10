#!/bin/bash
#SBATCH --job-name=sft_ablation_inference
#SBATCH --output=sft_ablation_inference_%j.out
#SBATCH --error=sft_ablation_inference_%j.err
#SBATCH --account=gts-rwilson337
#SBATCH --nodes=1
#SBATCH --gres=gpu:H200:1
#SBATCH --mem-per-gpu=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --tmp=120G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hanboxie1997@gatech.edu

module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning

cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning
export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache
# Optional: set HF_TOKEN in your environment before sbatch if using gated/private models
# export HF_TOKEN="..."

# Run SFT ablation (choose sft_source via YAML: inference.sft_source: sft | centaur)
python sft_ablation_inference.py --config configs/sft_ablation_inference.yaml


