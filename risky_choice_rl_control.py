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
    pattern = r"```json\s*({[\s\S]*?})\s*```"
    responses = [completion[0]["content"] for completion in completions]
    
    for completion, gt in zip(responses, bRate):
        reward_value = 0.0
        matches = list(re.finditer(pattern, completion, re.DOTALL))
        
        if matches:
            if len(matches) == 1:
                reward_value += 0.25
            
            first_pos = matches[0].start()
            reward_value += max(min(first_pos * 1e-4, 0.25), 0.0)
            
            json_content = matches[0].group(1)
            json_data = json.loads(json_content)
            option_A = json_data["option_A"]
            option_B = json_data["option_B"]
        
        rewards.append(reward_value)
        
        if random.random() < 0.05:
            os.makedirs("completion_samples", exist_ok=True)
            log_file = os.path.join("completion_samples", "control_completion_samples.txt")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n\n========At step {global_step}===========\n")  
                f.write(f"Ground truth bRate: {gt}\n")
                f.write("Full Completion:\n")
                f.write(completion + "\n")
                f.write(f"JSON Matches Found: {len(matches)}\n")
                if matches:
                    f.write(f"Extracted JSON: {json_content}\n")
                    try:
                        f.write(f"Parsed option_A: {option_A}, option_B: {option_B}\n")
                    except NameError:
                        f.write("Parsing failed: 'option_A' or 'option_B' missing\n")
                f.write(f"Assigned Reward: {reward_value}\n")
    
    return rewards


def prediction_reward_func(completions, bRate, bRate_std, **kwargs):
    """
    Extracts 'option_B' from the JSON output and computes rewards based on accuracy.
    Uses Negative Cross-Entropy (NCE) as the reward metric.

    Args:
        completions (list[str]): Model-generated outputs.
        bRate (list[float]): Ground truth values for 'option_B'.
        bRate_std (list[float]): Standard deviation of ground truth values.

    Returns:
        list[float]: Reward scores.
    """
    rewards = []
    global_step = kwargs.get("global_step", "N/A")
    pattern = r"```json\s*({[\s\S]*?})\s*```"
    
    for completion, gt_bRate, gt_bRate_std in zip(completions, bRate, bRate_std):
        reward_value = -10.0
        matches = list(re.finditer(pattern, completion, re.DOTALL))
        
        if matches:
            json_content = matches[0].group(1)
            try:
                json_data = json.loads(json_content)
                if "option_A" in json_data and "option_B" in json_data:
                    option_A = json_data["option_A"] / 100
                    option_B = json_data["option_B"] / 100
                    
                    reward_value = 0.0
                    coherence_reward = 0.0
                    ce_reward = 0.0
                    if option_A + option_B == 1.0 and 0.0 <= option_A <= 1.0 and 0.0 <= option_B <= 1.0:
                        coherence_reward = 0.5
                        option_A = max(min(option_A, 1 - 1e-4), 1e-4)
                        option_B = max(min(option_B, 1 - 1e-4), 1e-4)

                        cross_entropy = -(
                            (1 - gt_bRate) * math.log(option_A) + gt_bRate * math.log(option_B)
                        )
                        ce_reward = -cross_entropy
                        
                        # entropy_penalty = (option_A * math.log(option_A) + option_B * math.log(option_B)) * 0.9
                        # reward_value += entropy_penalty

                    reward_value = coherence_reward + ce_reward
            except json.JSONDecodeError:
                pass
        
        rewards.append(reward_value)
        
        if random.random() < 0.05 and (gt_bRate - option_B)**2 < 0.02:
            os.makedirs("completion_samples", exist_ok=True)
            log_file = os.path.join("completion_samples", "successful_nce_control_samples.txt")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n\n========At step {global_step}===========\n")
                f.write(f"Ground truth bRate: {gt_bRate}\n")
                f.write(f"Ground truth bRate_std: {gt_bRate_std}\n")
                f.write("Full Completion:\n")
                f.write(completion + "\n")
                f.write(f"Extracted JSON: {json_content}\n")
                f.write(f"Extracted option_B: {option_B * 100}\n")
                f.write(f"Assigned Coherence Reward: {coherence_reward}\n")
                f.write(f"Assigned CE Reward: {ce_reward}\n")
                f.write(f"Assigned Total Reward: {reward_value}\n")
    
    return rewards



def get_checkpoint(training_args: GRPOConfig):
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    return last_checkpoint

# class PatchedGRPOTrainer(GRPOTrainer):
#     def compute_loss(self, model, inputs, num_items_in_batch):
#         """
#         Override compute_loss to disable TRL's hook addition that conflicts with DeepSpeed ZeRO partitioning.
#         """
#         import trl.models.utils as utils
#         # Save the original add_hooks function.
#         original_add_hooks = utils.add_hooks
#         # Replace add_hooks with a no-op: simply return the model without modification.
#         utils.add_hooks = lambda model: model
#         try:
#             # Call the original compute_loss.
#             loss = super().compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
#         finally:
#             # Always restore the original add_hooks function.
#             utils.add_hooks = original_add_hooks
#         return loss
# ----------------------------
# Checkpoint evaluation callback
# ----------------------------
# class CheckpointEvaluationCallback(TrainerCallback):
#     def __init__(self, trainer, tokenizer):
#         self.trainer = trainer
#         self.tokenizer = tokenizer  # Used for evaluation/decoding if needed

#     def on_save(self, args, state, control, **kwargs):
#         trainer = self.trainer
#         if trainer is None:
#             return control

#         # Synchronize processes.
#         trainer.accelerator.wait_for_everyone()

#         # Temporarily replace the data collator with the default one.
#         from transformers import DefaultDataCollator
#         old_collator = getattr(trainer, "data_collator", None)
#         trainer.data_collator = DefaultDataCollator()

#         # Monkey-patch TRL’s add_hooks to a no-op.
#         import trl.models.utils as utils
#         original_add_hooks = utils.add_hooks
#         utils.add_hooks = lambda model: model

#         try:
#             # Get one (or a small batch) from the evaluation dataloader,
#             # reusing the same forward pass as training.
#             eval_dataloader = trainer.get_eval_dataloader()
#             try:
#                 single_batch = next(iter(eval_dataloader))
#             except StopIteration:
#                 raise RuntimeError("The evaluation dataset appears to be empty.")

#             # Ensure the model is in eval() mode.
#             trainer.model.eval()

#             # Run the forward pass without gradients and with AMP disabled.
#             with torch.no_grad():
#                 with torch.cuda.amp.autocast(enabled=False):
#                     try:
#                         outputs = trainer.model(**single_batch)
#                     except RuntimeError as e:
#                         if "weight must be 2-D" in str(e):
#                             # As a fallback, gather the input embedding parameters.
#                             if hasattr(trainer.model, "get_input_embeddings"):
#                                 embedding_layer = trainer.model.get_input_embeddings()
#                             elif hasattr(trainer.model, "module") and hasattr(trainer.model.module, "get_input_embeddings"):
#                                 embedding_layer = trainer.model.module.get_input_embeddings()
#                             else:
#                                 embedding_layer = None

#                             if embedding_layer is not None:
#                                 with GatheredParameters(embedding_layer.weight, modifier_rank=0):
#                                     outputs = trainer.model(**single_batch)
#                             else:
#                                 raise e
#                         else:
#                             raise e

#             # Use outputs.logits if available.
#             predictions = outputs.logits if hasattr(outputs, "logits") else outputs

#             # Decode predictions.
#             if predictions is not None:
#                 decoded_preds = self.tokenizer.batch_decode(
#                     predictions, skip_special_tokens=True
#                 )
#             else:
#                 decoded_preds = None

#             # Compute rewards from predictions.
#             reward_format = None
#             reward_prediction = None
#             if decoded_preds is not None:
#                 # (Assumes these functions are defined elsewhere.)
#                 batch_rewards_format = format_reward_func(decoded_preds)
#                 batch_rewards_prediction = prediction_reward_func(decoded_preds)

#                 if isinstance(batch_rewards_format, (list, tuple)) and len(batch_rewards_format) > 0:
#                     reward_format = sum(batch_rewards_format) / len(batch_rewards_format)
#                 else:
#                     reward_format = batch_rewards_format

#                 if isinstance(batch_rewards_prediction, (list, tuple)) and len(batch_rewards_prediction) > 0:
#                     reward_prediction = sum(batch_rewards_prediction) / len(batch_rewards_prediction)
#                 else:
#                     reward_prediction = batch_rewards_prediction

#             # Pack the computed reward metrics.
#             eval_results = {
#                 "reward_format": reward_format,
#                 "reward_prediction": reward_prediction,
#             }

#         finally:
#             # Restore monkey-patching and the original data collator.
#             utils.add_hooks = original_add_hooks
#             if old_collator is not None:
#                 trainer.data_collator = old_collator
#             else:
#                 del trainer.data_collator

#         # Only the main process logs and writes the results.
#         if trainer.accelerator.is_main_process:
#             logger.info(f"Checkpoint evaluation metrics at step {state.global_step}: {eval_results}")
#             print(f"DEBUG: Evaluation metrics at step {state.global_step}: {eval_results}")
#             trainer.log_metrics("eval", eval_results)

#         return control
    
# ----------------------------
# Main GRPO Function
# ----------------------------
def grpo_function(model_args: ModelConfig, script_args: ScriptArguments, training_args: GRPOConfig):
    # Load the tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        script_args.tokenizer_name_or_path if script_args.tokenizer_name_or_path else model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load the dataset.
    dataset = load_dataset(script_args.dataset_id_or_path, split=script_args.dataset_splits)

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
            }
        ]
        return {
            "prompt": tokenizer.apply_chat_template(r1_prefix, tokenize=False, continue_final_message=True),
            "bRate": bRate,
            "bRate_std": bRate_std,
        }

    dataset = dataset.map(lambda x: generate_r1_prompt(x["text"], x["bRate"], x["bRate_std"]))

    #shuffle the dataset
    dataset = dataset.shuffle(seed=3000)

    # Split the dataset into training and evaluation sets.
    # train_test_split = dataset.train_test_split(test_size=0.1, seed=42)
    # train_dataset = train_test_split["train"]

    # Prepare the test dataset and select a subset.
    # test_dataset = train_test_split["test"].shuffle(seed=42).select(range(10))
    
    # # Pre-tokenize evaluation dataset once so that each process receives a batched dictionary.
    # def pre_tokenize_for_eval(example):
    #     original_prompt = example["prompt"]
    #     # Remove return_tensors="pt" so we get regular lists.
    #     tokenized = tokenizer(original_prompt, truncation=True, padding="max_length")
    #     example["input_ids"] = tokenized["input_ids"]
    #     example["attention_mask"] = tokenized["attention_mask"]
    #     example["prompt_text"] = original_prompt
    #     return example
        
    # test_dataset = test_dataset.map(pre_tokenize_for_eval)


    # Instantiate the GRPO trainer.
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=[format_reward_func, prediction_reward_func],
        args=training_args,
        train_dataset=dataset,
        eval_dataset=dataset,
        peft_config=get_peft_config(model_args),
    )
    print('trainer.peft_config: ', trainer.peft_config)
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




    # # Replace the trainer's reward functions with the wrapped versions.
    # trainer.reward_funcs = [wrap_reward_func(func) for func in trainer.reward_funcs]
    # Add the checkpoint evaluation callback.
    # trainer.add_callback(CheckpointEvaluationCallback(trainer, tokenizer))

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
    print('model_args: ', model_args)
    print('script_args: ', script_args)
    print('training_args: ', training_args)
    grpo_function(model_args, script_args, training_args)

if __name__ == "__main__":
    main()
