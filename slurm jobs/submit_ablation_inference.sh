#!/bin/bash
#SBATCH --job-name=ablation_inference     # Job name
#SBATCH --output=ablation_inference_%j.out         # Standard output log (%j will be replaced by job ID)
#SBATCH --error=ablation_inference_%j.err          # Standard error log (%j will be replaced by job ID)
#SBATCH --account=gts-rwilson337         # Account name
#SBATCH --nodes=1                                # Request 1 node
#SBATCH --gres=gpu:H200:2                        # Request 4 A100 GPUs
#SBATCH --mem-per-gpu=64G                        # Memory allocated per GPU
#SBATCH --cpus-per-task=8                        # Number of CPU cores per task
#SBATCH --time=4:00:00                          # Time limit: 24 hours
#SBATCH --tmp=120G                               # Temporary disk storage
#SBATCH --mail-type=BEGIN,END,FAIL               # Email notifications for job events
#SBATCH --mail-user=hanboxie1997@gatech.edu

# Load Anaconda module (adjust the module name if needed)
module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning  # Activate your environment

# Change to the project directory
cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning
export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache
# Optional: set HF_TOKEN in your environment before sbatch if using gated/private models
# export HF_TOKEN="..."

# Run ablation inference in a single process (vLLM handles tensor parallel internally)
python ablation_inference.py --config configs/grpo_inference_config.yaml