#!/bin/bash
#SBATCH --job-name=llm_rl_reasoning_training     # Job name
#SBATCH --output=llm_rl_reasoning_%j.out         # Standard output log (%j will be replaced by job ID)
#SBATCH --error=llm_rl_reasoning_%j.err          # Standard error log (%j will be replaced by job ID)
#SBATCH --account=gts-rwilson337-postpaid         # Account name
#SBATCH --nodes=1                                # Request 1 node
#SBATCH --gres=gpu:H200:8                        # Request 4 A100 GPUs
#SBATCH --mem-per-gpu=64G                        # Memory allocated per GPU
#SBATCH --cpus-per-task=8                        # Number of CPU cores per task
#SBATCH --time=24:00:00                          # Time limit: 24 hours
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

# Launch the training script using srun (the trainer should be set up for distributed training)
accelerate launch --num_processes 6 --config_file configs/deepspeed_zero3.yaml risky_choice_rl_problem_choice.py --config configs/grpo_demo_individual_config.yaml