import logging
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime
from transformers import DefaultDataCollator
from deepspeed.runtime.zero.partition_parameters import GatheredParameters
import numpy as np
# Set environment variable for HF Hub transfers.
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers.trainer_utils import get_last_checkpoint
from transformers import AutoTokenizer, TrainerCallback, AutoModelForCausalLM
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer, get_peft_config, ModelConfig, TrlParser
from torch.utils.data import DataLoader
import openai
from concurrent.futures import ThreadPoolExecutor
import time
import copy
from accelerate.utils import extract_model_from_parallel
import json
import math
from peft import LoraConfig, PeftModel, get_peft_model

########################
# Custom dataclasses
########################
@dataclass
class ScriptArguments:
    dataset_id_or_path: str = "xhb120633/choice_13k"
    dataset_splits: str = "train"
    tokenizer_name_or_path: str = None

########################
# Setup logging
########################
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logger.addHandler(handler)

########################
# Helper functions
########################

def format_reward_func(completions, bRate, **kwargs):
    """
    Args:
        completions (list[str]): Generated outputs.
        bRate (list[float]): Expected answers.

    Returns:
        list[float]: Reward scores.
    """
    rewards = []
    global_step = kwargs.get("global_step", None)

    # Regex pattern to match JSON
    pattern = r"```json\s*({[\s\S]*?})\s*```"

    for resp, ans in zip(completions, bRate):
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

        # Logging mechanism
        if random.random() < 0.01:  # Log ~1% of cases for debugging
            os.makedirs("completion_samples", exist_ok=True)
            log_file = os.path.join("completion_samples", "completion_samples.txt")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n\n========At step {global_step}===========\n")
                f.write("Full Completion:\n")
                f.write(resp + "\n")
                f.write(f"JSON Matches Found: {len(matches)}\n")
                if matches:
                    f.write(f"First JSON Position: {first_pos}\n")
                f.write(f"Assigned Reward: {rew:.4f}\n")

    return rewards


def prediction_reward_func(completions, bRate, bRate_std, **kwargs):
    """
    Extracts 'option_B' from the JSON output and computes rewards based on accuracy.
    Uses 1 - Absolute Error as the reward metric.

    Args:
        completions (list[str]): Model-generated outputs.
        bRate (list[float]): Ground truth values for 'option_B'.
        bRate_std (list[float]): Standard deviation of ground truth values.

    Returns:
        list[float]: Reward scores.
    """
    rewards = []
    global_step = kwargs.get("global_step", "N/A")

    for resp, ans in zip(completions, bRate):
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

        # Log only a random subset (1% chance) of cases
        if random.random() < 0.01 and rew > 0.95:
            os.makedirs("completion_samples", exist_ok=True)
            log_file = os.path.join("completion_samples", "successful_mse_lora_samples.txt")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n\n========At step {global_step}===========\n")
                f.write(f"Ground truth bRate: {ans}\n")
                f.write("Full Completion:\n")
                f.write(resp + "\n")
                if matches:
                    try:
                        f.write(f"Extracted JSON: {matches[0].group(1)}\n")
                        f.write(f"Extracted option_B: {p_B}\n")
                    except:
                        pass
                f.write(f"Assigned Reward (1 - MAE): {rew}\n")

    return rewards



def get_checkpoint(training_args: GRPOConfig):
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    return last_checkpoint

# ----------------------------
# Main GRPO Function
# ----------------------------
def grpo_function(model_args: ModelConfig, script_args: ScriptArguments, training_args: GRPOConfig):
    # Load the tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        script_args.tokenizer_name_or_path if script_args.tokenizer_name_or_path else model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        use_cache=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load the dataset.
    dataset = load_dataset(script_args.dataset_id_or_path, split=script_args.dataset_splits)
    dataset = dataset.shuffle(seed=3000)
    # Prepare the prompt.
    def generate_r1_prompt(task_context, bRate, bRate_std):
        r1_prefix = [
            {
                "role": "user",
                "content": (
                    "You are a knowledgeable and insightful psychological theorist, skilled in analyzing human behavior, "
                    "cognition, and decision-making. You will be shown two options, A and B. "
                    "Your task is to estimate the proportion of people who will choose each option. "
                    "First, explain your reasoning step by step. "
                    "Then, provide your final estimates in JSON format, ensuring that: "
                    '"option_A" represents the percentage of people choosing Option A; '
                    '"option_B" represents the percentage of people choosing Option B; '
                    "The values must be numbers between 0 and 100 (inclusive); "
                    'The sum of "option_A" and "option_B" must equal 100.\n\n'
                    "Now, analyze the following decision-making task and predict the proportion of participants "
                    "who will choose each option:\n\n"
                    f"{task_context}"
                ),
            },
            {
                "role": "assistant",
                "content": " "
            }
        ]
        return {
            "prompt": tokenizer.apply_chat_template(r1_prefix, tokenize=False, continue_final_message=True),
            "bRate": bRate,
            "bRate_std": bRate_std,
        }

    dataset = dataset.map(lambda x: generate_r1_prompt(x["text"], x["bRate"], x["bRate_std"]))

    # Split the dataset into training and evaluation sets.
    # train_test_split = dataset.train_test_split(test_size=0.1, seed=42)
    # train_dataset = train_test_split["train"]

    # Prepare the test dataset and select a subset.
    # test_dataset = train_test_split["test"].shuffle(seed=42).select(range(10))
    

    # Instantiate the GRPO trainer.
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=[format_reward_func, prediction_reward_func],
        args=training_args,
        train_dataset=dataset,
        eval_dataset=dataset,
        peft_config=get_peft_config(model_args),
    )
    # Wrap the reward functions to inject the current global_step from the trainer's state.
    def wrapped_format_reward_func(*args, **kwargs):
        # Use the GPU reference model
        kwargs["global_step"] = trainer.state.global_step

        return format_reward_func(*args, **kwargs)

    # Create a wrapped reward function that uses the GPU reference model
    def wrapped_prediction_reward_func(*args, **kwargs):
        kwargs["global_step"] = trainer.state.global_step
        
        return prediction_reward_func(*args, **kwargs)


    trainer.reward_funcs = [wrapped_format_reward_func, wrapped_prediction_reward_func]


    # Resume training if a checkpoint exists.
    last_checkpoint = get_checkpoint(training_args)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint}.")

    logger.info(f'*** Starting training {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} for {training_args.num_train_epochs} epochs ***')
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    logger.info("*** Training complete ***")

    # Save model and create model card.
    logger.info("*** Saving model ***")
    trainer.model.config.use_cache = True
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Ensure all processes have loaded before saving the tokenizer.
    training_args.distributed_state.wait_for_everyone()
    tokenizer.save_pretrained(training_args.output_dir)
    logger.info(f"Tokenizer saved to {training_args.output_dir}")

    if trainer.accelerator.is_main_process:
        trainer.create_model_card({"tags": ["rl", "grpo", "tutorial", "philschmid"]})

    if training_args.push_to_hub is True:
        logger.info("Pushing to hub...")
        trainer.push_to_hub()

    logger.info("*** Training complete! ***")

def main():
    parser = TrlParser((ModelConfig, ScriptArguments, GRPOConfig))
    model_args, script_args, training_args = parser.parse_args_and_config()
    grpo_function(model_args, script_args, training_args)

if __name__ == "__main__":
    main()
