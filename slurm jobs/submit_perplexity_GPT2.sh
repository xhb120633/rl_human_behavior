#!/bin/bash
#SBATCH --job-name=perplexity_GPT2    
#SBATCH --output=perplexity_GPT2_%j.out         
#SBATCH --error=perplexity_GPT2_%j.err          
#SBATCH --account=gts-rwilson337-postpaid        
#SBATCH --nodes=1                                
#SBATCH --gres=gpu:H200:8                        
#SBATCH --mem-per-gpu=64G                        # Full H200 VRAM
#SBATCH --cpus-per-task=32                       # Increased for better parallelization
#SBATCH --time=12:00:00                          
#SBATCH --tmp=200G                               # Increased for larger batches
#SBATCH --mail-type=BEGIN,END,FAIL               
#SBATCH --mail-user=hanboxie1997@gatech.edu

# Load Anaconda module
module load anaconda3/2023.03
source $(conda info --base)/etc/profile.d/conda.sh
conda activate rl_reasoning

# Change to the project directory
cd /storage/coda1/p-rwilson337/0/hxie88/llm_rl_reasoning
export HF_HOME=/storage/coda1/p-rwilson337/0/hxie88/hf_cache

# Set environment variables for better GPU utilization
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=true

# Launch the perplexity calculation script with optimized parameters
srun python rl_reasoning/perplexity_GPT2.py \
    --results_dir ./results/eval_results \
    --base_model Qwen2.5-7B-Instruct \
    --model_name "Qwen/Qwen2.5-7B-Instruct" \
    --trust_remote_code \
    --max_length 2048 \
    --prompt_max_length 1024 \
    --batch_size 32 \
    --questions_per_batch 16