import torch
from utils import get_choices13k
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model
from trl import GRPOConfig, GRPOTrainer
from datasets import Dataset
import copy
import re
import json
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["WANDB_DISABLED"] = "true"
device = "cuda" if torch.cuda.is_available() else "cpu"

# model_dir = "/scratch/gpfs/jz5204/.cache/huggingface/hub/man_Qwen3B" #Qwen-2.5-3B-Instruct
model_dir = "/scratch/gpfs/jz5204/.cache/huggingface/hub/man_Qwen7B" #Qwen-2.5-7B-Instruct
# model_dir = "outputs/Qwen-7B-GRPO/checkpoint-5000" # RL model
# model_dir = "/scratch/gpfs/jz5204/.cache/huggingface/hub/man_Gemma9B" #Gemma-2-9B-Instruct
data_folder = "human_data/hf_files/curriculum/deduplicate_train" # training data folder

if "Qwen3B" in model_dir:
    model_name = "qwen/Qwen-2.5-3B-Instruct"
    output_dir = "outputs/Qwen-3B-GRPO"
    run_name = "Qwen-2.5-3B-GRPO-choices13k"
elif "Qwen7B" in model_dir:
    model_name = "qwen/Qwen-2.5-7B-Instruct"
    output_dir = "outputs/Qwen-7B-GRPO"
    run_name = "Qwen-2.5-7B-GRPO-choices13k"
elif "Gemma" in model_dir:
    model_name = "google/Gemma-2-9B-Instruct"
    output_dir = "outputs/Gemma-9B-GRPO"
    run_name = "Gemma-2-9B-GRPO-choices13k"

# Load and prep dataset
train_dataset = get_choices13k(data_folder) # no train-test split
train_dataset = train_dataset.shuffle(seed=3000) # shuffle training set
print('='*10, len(train_dataset))
print(train_dataset[:3])
# train_dataset = train_dataset.select(range(10_000, len(train_dataset), 1)) # pickup from the last checkpoint

base_model = AutoModelForCausalLM.from_pretrained(
    model_dir, 
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map=None,
    local_files_only=True,
    use_cache=False,
)
print(base_model)
tokenizer = AutoTokenizer.from_pretrained(model_dir, 
                                          use_cache=False,
                                          padding_side='left',
                                          local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

peft_config = LoraConfig(
    r=32,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    task_type="CAUSAL_LM",
    lora_dropout=0.05,
    bias="none",
)

# Reward functions
def correctness_reward_func(completions, answer, answer_std, ids, **kwargs) -> list[float]:
    responses = [completion[0]['content'] for completion in completions]
    rewards = []
    for resp, ans in zip(responses, answer):
        pattern = r"```json\s*({[\s\S]*?})\s*```" # Extract JSON using regex
        matches = list(re.finditer(pattern, resp, re.DOTALL))
        rew = 0.0
        if matches:
            try:
                json_str = matches[0].group(1)  # Extract first matched JSON string
                parsed_data = json.loads(json_str)  # Convert to Python dictionary
                p_A = parsed_data["option_A"]/100
                p_B = parsed_data["option_B"]/100
                if abs(p_A + p_B - 1.0)<=1e-2 and 0.0 <= p_A <= 1.0 and 0.0 <= p_B <= 1.0:
                    abs_err = abs(p_B-ans) # absolute error
                    rew = 1.0-abs_err 
            except Exception as e:
                pass
        rewards.append(rew)      
    return rewards

def format_reward_func(completions, **kwargs) -> list[float]:
    pattern = r"```json\s*({[\s\S]*?})\s*```"
    responses = [completion[0]["content"] for completion in completions]
    rewards = []
    for resp in responses:
        matches = list(re.finditer(pattern, resp, re.DOTALL))
        rew = 0.0
        if matches:
            # component 1: number of JSON should be 1
            if len(matches)==1:
                rew += 0.25
            # component 2: first JSON should be far away from the beginning of the text
            first_pos = matches[0].start()
            if first_pos>=500:
                rew += 0.25
        rewards.append(rew)
    return rewards

# Training configs
training_args = GRPOConfig(
    output_dir=output_dir,
    run_name=run_name,
    learning_rate = 3e-6, # 
    adam_beta1 = 0.9,
    adam_beta2 = 0.99,
    weight_decay = 0.1,
    warmup_ratio = 0.03,
    lr_scheduler_type='constant_with_warmup', # 'constant_with_warmup', # cosine
    logging_steps=1,
    bf16=True,
    per_device_train_batch_size=4, 
    gradient_accumulation_steps=10,
    num_generations=12, # num_generations <= per_device_train_batch_size * num_processes (exclud. vllm GPUs)
    max_prompt_length=250,
    max_completion_length=1024, 
    num_train_epochs=3, # number of epochs 
    save_steps=200,
    max_grad_norm=0.8, #default is 1.0
    report_to="none",
    log_on_each_node=False,
    beta=1e-4,  # 0.0 = reference model is not loaded
    seed=3000,
    temperature=1.0, #default is 0.9
    top_p=1.0, #default is 1.0
    top_k=80, #default is 50
    repetition_penalty=1.0, # default is 1.0
    scale_rewards=False, # whether use GRPO's std normalization (False = no std normalization)
    num_iterations=2, # reuse same completions for num_iterations gradient updates
    log_completions=False,
    epsilon=0.2,
    epsilon_high=0.28, # clip higher values to encourage exploration
    # gradient_checkpointing=True, # conflict with use_cache=False
    use_vllm=True,
    # vllm_device="cuda:1",
    vllm_gpu_memory_utilization=0.8,
)

rl_trainer = GRPOTrainer(
    model=base_model,
    processing_class=tokenizer,
    reward_funcs=[
        correctness_reward_func,
        format_reward_func],
    args=training_args,
    train_dataset=train_dataset,    
    peft_config=peft_config, # LoRA was added manually above
)

rl_trainer.train()