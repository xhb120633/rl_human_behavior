#!/bin/bash
#SBATCH --job-name=cluster_analysis     # Job name
#SBATCH --output=cluster_analysis_%j.out         # Standard output log (%j will be replaced by job ID)
#SBATCH --error=cluster_analysis_%j.err          # Standard error log (%j will be replaced by job ID)
#SBATCH --account=gts-rwilson337-postpaid        # Account name
#SBATCH --nodes=1                                # Request 1 node
#SBATCH --partition=cpu-large                   # Partition name
#SBATCH --cpus-per-task=24                        # Number of CPU cores per task
#SBATCH --time=2:00:00                          # Time limit: 24 hours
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
srun python cluster_analysis.py --data_type thought --pca_dims 150 