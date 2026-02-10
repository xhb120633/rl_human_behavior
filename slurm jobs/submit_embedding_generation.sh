#!/bin/bash
#SBATCH --job-name=embedding_generation     # Job name
#SBATCH --output=embedding_generation_%j.out         # Standard output log (%j will be replaced by job ID)
#SBATCH --error=embedding_generation_%j.err          # Standard error log (%j will be replaced by job ID)
#SBATCH --account=gts-rwilson337-postpaid        # Account name
#SBATCH --nodes=1                                # Request 1 node
#SBATCH --gres=gpu:H200:2                        # Request 4 A100 GPUs
#SBATCH --mem-per-gpu=64G                        # Memory allocated per GPU
#SBATCH --cpus-per-task=8                        # Number of CPU cores per task
#SBATCH --time=4:00:00                          # Time limit: 24 hours
#SBATCH --tmp=120G                               # Temporary disk storage
#SBATCH --mail-type=BEGIN,END,FAIL               # Email notifications for job events
#SBATCH --mail-user=hanboxie1997@gatech.edu

module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning  # Activate your environment

# Change to the project directory
cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning

export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache
export TORCH_DTYPE=bfloat16

# Launch the embedding generation script
python embedding_generator.py
