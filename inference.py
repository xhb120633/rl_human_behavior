import logging
import os
import torch
import random
import re
import json
import yaml
import time
import copy
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser
from datasets import load_dataset
from torch.utils.data import DataLoader
import traceback
import openai
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import shutil  # For directory removal
########################
# Custom dataclasses
########################
@dataclass
class ModelConfig:
    name_or_path: str
    tokenizer_name_or_path: Optional[str]
    torch_dtype: str
    trust_remote_code: bool = True
    model_revision: str = "main"  # Added to align with training code

@dataclass
class InferenceConfig:
    batch_size: int
    num_samples_per_question: int
    max_new_tokens: int
    temperature: float
    save_results: bool
    output_dir: str
    checkpoint_model_dir: Optional[str] = None
    use_vllm_lora: bool = True

@dataclass
class VLLMConfig:
    enabled: bool
    tensor_parallel_size: Optional[int]
    gpu_memory_utilization: float
    max_num_batched_tokens: int
    max_num_seqs: int
    enforce_eager: bool
    max_model_len: Optional[int] = None
    quantization: Optional[str] = None
    dtype: Optional[str] = None

@dataclass
class DatasetConfig:
    id_or_path: str
    split: str

@dataclass
class LoggingConfig:
    log_level: str
    log_sample_rate: float

@dataclass
class EvaluationConfig:
    evaluate_type: str  # "base_model" or "checkpoint"
    model_dir: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    max_checkpoints: int = 100

@dataclass
class Config:
    model: ModelConfig
    inference: InferenceConfig
    vllm: VLLMConfig
    dataset: DatasetConfig
    logging: LoggingConfig
    evaluation: EvaluationConfig

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        def _filter_kwargs(d: Dict[str, Any], dc) -> Dict[str, Any]:
            allowed = set(getattr(dc, "__annotations__", {}).keys())
            return {k: v for k, v in (d or {}).items() if k in allowed}

        # Build evaluation config with safe defaults if section/keys are missing
        evaluation_section = config_dict.get('evaluation') or {}
        if 'evaluate_type' not in evaluation_section or not evaluation_section.get('evaluate_type'):
            evaluation_section = {**evaluation_section, 'evaluate_type': 'base_model'}

        return cls(
            model=ModelConfig(**_filter_kwargs(config_dict.get('model'), ModelConfig)),
            inference=InferenceConfig(**_filter_kwargs(config_dict.get('inference'), InferenceConfig)),
            vllm=VLLMConfig(**_filter_kwargs(config_dict.get('vllm'), VLLMConfig)),
            dataset=DatasetConfig(**_filter_kwargs(config_dict.get('dataset'), DatasetConfig)),
            logging=LoggingConfig(**_filter_kwargs(config_dict.get('logging'), LoggingConfig)),
            evaluation=EvaluationConfig(**_filter_kwargs(evaluation_section, EvaluationConfig))
        )
    
@dataclass
class ConfigArguments:
    """Arguments for configuration file path"""
    config: str = field(
        metadata={
            "help": "Path to the YAML configuration file"
        }
    )

########################
# Setup logging
########################
def setup_logging(config: LoggingConfig) -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=getattr(logging, config.log_level.upper())
    )
    logger = logging.getLogger(__name__)
    return logger

def find_latest_checkpoint(checkpoint_dir: str) -> str:
    """
    Find the latest checkpoint in the given directory based on step number.
    Handles checkpoint directories like 'checkpoint-1000', 'checkpoint-1200', etc.
    """
    candidates = [
        d for d in os.listdir(checkpoint_dir)
        if os.path.isdir(os.path.join(checkpoint_dir, d)) and d.startswith("checkpoint-")
    ]
    if not candidates:
        raise ValueError(f"No checkpoint directories found in {checkpoint_dir}")
    steps = [int(d.split("-")[1]) for d in candidates if "-" in d]
    if not steps:
        raise ValueError(f"No valid checkpoint step directories in {checkpoint_dir}")
    latest = f"checkpoint-{max(steps)}"
    return os.path.join(checkpoint_dir, latest)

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

def generate_prompt(tokenizer, task_context, bRate, bRate_std):
    """Generate prompt with the same format as in training"""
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

def _evaluate_single_model(config: Config, logger: logging.Logger, output_dir: str):
    """Helper function containing the evaluation logic for a single model"""
    logger.info(f"Starting evaluation with model: {config.model.name_or_path}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    results_file = os.path.join(output_dir, "detailed_results.jsonl") if config.inference.save_results else None
    
    # Initialize tokenizer
    tokenizer_path = config.model.tokenizer_name_or_path or config.model.name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=config.model.trust_remote_code,
        revision=config.model.model_revision
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load dataset and preprocess
    logger.info(f"Loading dataset: {config.dataset.id_or_path}")
    raw_dataset = load_dataset(config.dataset.id_or_path, split=config.dataset.split)
    dataset = raw_dataset.map(
        lambda x: generate_prompt(tokenizer, x["text"], x["bRate"], x["bRate_std"])
    )
    logger.info(f"Dataset processed with proper prompt formatting: {len(dataset)} examples")
    
    # Resolve model path; optionally prepare LoRA adapter if provided
    model_path = config.model.name_or_path
    lora_adapter_dir: Optional[str] = None
    latest_checkpoint = None
    if config.inference.checkpoint_model_dir:
        adapter_root = config.inference.checkpoint_model_dir
        # If a specific checkpoint directory is provided (leaf), use it directly;
        # otherwise, resolve to the latest child checkpoint directory.
        base_name = os.path.basename(adapter_root.rstrip("/\\"))
        adapter_file = os.path.join(adapter_root, "adapter_model.safetensors")
        if (base_name.startswith("checkpoint-") or base_name.startswith("checkpoint_")
                or os.path.isfile(adapter_file)):
            latest_checkpoint = adapter_root
        else:
            latest_checkpoint = find_latest_checkpoint(adapter_root)
        logger.info(f"Using LoRA adapter from: {latest_checkpoint}")
        # If vLLM is enabled and native LoRA is requested, avoid merging and pass adapter to vLLM
        if config.vllm.enabled and config.inference.use_vllm_lora:
            lora_adapter_dir = latest_checkpoint
        else:
            # Merge LoRA (optimize for single-process GPU when available; fallback to CPU rank0 for distributed)
            merged_dir = os.path.join("outputs", "merged_lora_model")
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            world_size = int(os.environ.get("WORLD_SIZE", "1"))

            def ddp_barrier():
                try:
                    import torch.distributed as dist
                    if dist.is_available() and dist.is_initialized():
                        dist.barrier()
                except Exception:
                    pass

            try:
                if world_size <= 1 and torch.cuda.is_available():
                    logger.info(f"Merging LoRA adapter from: {latest_checkpoint} on GPU (single process)")
                    from peft import PeftModel
                    base_model = AutoModelForCausalLM.from_pretrained(
                        config.model.name_or_path,
                        device_map="auto",
                        torch_dtype=getattr(torch, config.model.torch_dtype),
                        trust_remote_code=config.model.trust_remote_code,
                        revision=config.model.model_revision,
                    )
                    lora_model = PeftModel.from_pretrained(base_model, latest_checkpoint)
                    merged_model = lora_model.merge_and_unload()
                    shutil.rmtree(merged_dir, ignore_errors=True)
                    os.makedirs(merged_dir, exist_ok=True)
                    merged_model.save_pretrained(merged_dir)
                    tokenizer.save_pretrained(merged_dir)
                    del base_model, lora_model, merged_model
                    torch.cuda.empty_cache()
                    logger.info(f"LoRA merged model saved to: {merged_dir}")
                else:
                    if local_rank == 0:
                        logger.info(f"Merging LoRA adapter from: {latest_checkpoint} on CPU (rank 0)")
                        from peft import PeftModel
                        base_model = AutoModelForCausalLM.from_pretrained(
                            config.model.name_or_path,
                            device_map="cpu",
                            trust_remote_code=config.model.trust_remote_code,
                            revision=config.model.model_revision,
                            low_cpu_mem_usage=True,
                        )
                        lora_model = PeftModel.from_pretrained(base_model, latest_checkpoint)
                        merged_model = lora_model.merge_and_unload()
                        shutil.rmtree(merged_dir, ignore_errors=True)
                        os.makedirs(merged_dir, exist_ok=True)
                        merged_model.save_pretrained(merged_dir)
                        tokenizer.save_pretrained(merged_dir)
                        del base_model, lora_model, merged_model
                        torch.cuda.empty_cache()
                        logger.info(f"LoRA merged model saved to: {merged_dir}")
                    ddp_barrier()
                    if local_rank != 0 and world_size > 1:
                        wait_secs = 0
                        while not os.path.exists(merged_dir) and wait_secs < 600:
                            time.sleep(1)
                            wait_secs += 1
                model_path = merged_dir
            except Exception as e:
                logger.error(f"Failed to merge LoRA adapter: {e}")
                raise
    
    # Initialize model
    use_vllm = bool(config.vllm.enabled)
    lora_request = None
    if use_vllm:
        try:
            from vllm import LLM, SamplingParams
            if lora_adapter_dir:
                try:
                    from vllm.lora.request import LoRARequest  # type: ignore
                except Exception:
                    lora_adapter_dir = None
            import logging as vllm_logging

            vllm_logger = logging.getLogger("vllm")
            original_vllm_level = vllm_logger.level
            vllm_logger.setLevel(logging.WARNING)

            tensor_parallel_size = (config.vllm.tensor_parallel_size or torch.cuda.device_count())
            logger.info(f"Initializing vLLM with {tensor_parallel_size} GPUs")

            def init_llm(current_model_path: str):
                return LLM(
                    model=current_model_path,
                    tensor_parallel_size=tensor_parallel_size,
                    gpu_memory_utilization=config.vllm.gpu_memory_utilization,
                    max_num_batched_tokens=config.vllm.max_num_batched_tokens,
                    max_num_seqs=config.vllm.max_num_seqs,
                    enforce_eager=config.vllm.enforce_eager,
                    trust_remote_code=config.model.trust_remote_code,
                    disable_log_stats=True
                )

            model = init_llm(model_path)
            if lora_adapter_dir:
                try:
                    if hasattr(model, "load_lora_adapters"):
                        model.load_lora_adapters([("sft", lora_adapter_dir)])
                        from vllm.lora.request import LoRARequest  # type: ignore
                        lora_request = LoRARequest("sft", 1.0)
                    else:
                        raise AttributeError("Dynamic LoRA loading not supported in this vLLM build.")
                except Exception as e:
                    logger.warning(f"vLLM LoRA loading failed ({e}). Falling back to merged model path.")
                    from peft import PeftModel
                    merged_dir = os.path.join("outputs", "merged_lora_model_vllm")
                    base_model = AutoModelForCausalLM.from_pretrained(
                        config.model.name_or_path,
                        device_map="auto",
                        torch_dtype=getattr(torch, config.model.torch_dtype),
                        trust_remote_code=config.model.trust_remote_code,
                        revision=config.model.model_revision,
                    )
                    lora_model = PeftModel.from_pretrained(base_model, lora_adapter_dir)
                    merged_model = lora_model.merge_and_unload()
                    shutil.rmtree(merged_dir, ignore_errors=True)
                    os.makedirs(merged_dir, exist_ok=True)
                    merged_model.save_pretrained(merged_dir)
                    tokenizer.save_pretrained(merged_dir)
                    del base_model, lora_model, merged_model
                    torch.cuda.empty_cache()
                    model = init_llm(merged_dir)
                    lora_request = None
                    logger.info(f"Initialized vLLM with merged model at: {merged_dir}")

            sampling_params = SamplingParams(
                n=config.inference.num_samples_per_question,
                temperature=config.inference.temperature,
                max_tokens=config.inference.max_new_tokens
            )
        except Exception as e:
            logger.warning(f"vLLM initialization failed ({e}). Falling back to standard PyTorch for this run.")
            use_vllm = False

    if not use_vllm:
        logger.info("Using standard PyTorch model")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=getattr(torch, config.model.torch_dtype),
            device_map="auto",
            trust_remote_code=config.model.trust_remote_code,
            revision=config.model.model_revision
        )
        model.eval()
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=config.inference.batch_size,
        shuffle=False,
        collate_fn=lambda batch: {
            k: [item[k] for item in batch] for k in batch[0].keys()
        }
    )
    
    # Evaluation loop
    all_results = []
    total_reward = 0.0
    total_samples = 0
    
    # Set up logging for OpenAI API calls
    httpx_logger = logging.getLogger("httpx")
    original_httpx_level = httpx_logger.level
    httpx_logger.setLevel(logging.WARNING)  # Suppress individual API call logs
    
    # Import tqdm for better progress tracking
    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
    
    # Create iterator with progress bar if tqdm is available
    if use_tqdm:
        total_batches = len(dataloader)
        dataloader_iter = tqdm(
            enumerate(dataloader), 
            total=total_batches,
            desc="Processing batches", 
            unit="batch"
        )
    else:
        dataloader_iter = enumerate(dataloader)
    
    # Helper function to extract predicted bRate from completions
    def extract_predicted_brates(completions):
        predicted_brates = []
        for completion in completions:
            try:
                match = re.search(r"<answer>([\s\S]*?)</answer>$", "<think>" + completion)
                pred_brate = float(match.group(1).strip()) if match else None
                predicted_brates.append(pred_brate)
            except (ValueError, AttributeError):
                predicted_brates.append(None)
        return predicted_brates
    
    # Process batches
    for batch_idx, batch in dataloader_iter:
        try:
            prompts = batch["prompt"]
            brates = batch["bRate"]
            brate_stds = batch["bRate_std"]
            
            # Generate completions
            if use_vllm:
                # Pass LoRA request if available
                try:
                    outputs = model.generate(
                        prompts,
                        sampling_params,
                        lora_request=lora_request if 'lora_request' in locals() and lora_request is not None else None
                    )
                except TypeError:
                    # Older vLLM without lora_request support
                    outputs = model.generate(prompts, sampling_params)
                
                # Process results for each prompt
                for prompt_idx, prompt_outputs in enumerate(outputs):
                    question_result = {
                        "question_id": batch_idx * config.inference.batch_size + prompt_idx,
                        "prompt": prompts[prompt_idx],
                        "ground_truth_brate": brates[prompt_idx],
                        "ground_truth_brate_std": brate_stds[prompt_idx],
                        "samples": []
                    }
                    
                    # Get completions for this prompt
                    completions = [output.text for output in prompt_outputs.outputs]
                    
                    # Process format rewards in batch
                    format_rewards = format_reward_func(
                        completions, 
                        [brates[prompt_idx]] * len(completions),
                        global_step=f"inference-{batch_idx}-{prompt_idx}"
                    )
                    
                    # Process prediction rewards in batch
                    prediction_rewards = prediction_reward_func(
                        completions,
                        [brates[prompt_idx]] * len(completions),
                        [brate_stds[prompt_idx]] * len(completions),
                        global_step=f"inference-{batch_idx}-{prompt_idx}"
                    )
                    
                    # Extract predicted brates
                    predicted_brates = extract_predicted_brates(completions)
                    
                    # Calculate average rewards and create sample results
                    sample_rewards = []
                    for sample_idx, (completion, format_reward, prediction_reward, predicted_brate) in enumerate(
                        zip(completions, format_rewards, prediction_rewards, predicted_brates)
                    ):
                        average_reward = (format_reward + prediction_reward) / 2.0
                        sample_rewards.append(average_reward)
                        
                        sample_result = {
                            "sample_id": sample_idx,
                            "completion": completion,
                            "format_reward": format_reward,
                            "prediction_reward": prediction_reward,
                            "average_reward": average_reward,
                            "predicted_brate": predicted_brate
                        }
                        question_result["samples"].append(sample_result)
                    
                    # Calculate metrics
                    question_result["metrics"] = {
                        "mean_reward": sum(sample_rewards) / len(sample_rewards) if sample_rewards else 0.0,
                        "std_reward": torch.tensor(sample_rewards).std().item() if sample_rewards else 0.0,
                        "max_reward": max(sample_rewards) if sample_rewards else 0.0,
                        "min_reward": min(sample_rewards) if sample_rewards else 0.0,
                        "num_valid_predictions": sum(1 for brate in predicted_brates if brate is not None)
                    }
                    
                    total_reward += question_result["metrics"]["mean_reward"]
                    total_samples += 1
                    
                    # Save results
                    if config.inference.save_results:
                        all_results.append(question_result)
                        if results_file:
                            with open(results_file, "a", encoding="utf-8") as f:
                                f.write(json.dumps(question_result) + "\n")
                    
                    # Log samples
                    if random.random() < config.logging.log_sample_rate:
                        best_sample = max(question_result["samples"],
                                        key=lambda x: x["average_reward"])
                        if best_sample["average_reward"] > 0.9:
                            log_file = os.path.join(output_dir, "successful_samples.txt")
                            with open(log_file, "a", encoding="utf-8") as f:
                                f.write(f"\n\n===Question {question_result['question_id']}===\n")
                                f.write(f"Ground truth bRate: {question_result['ground_truth_brate']}\n")
                                f.write(f"Best sample (id={best_sample['sample_id']}):\n")
                                f.write(f"Completion: {best_sample['completion']}\n")
                                f.write(f"Predicted bRate: {best_sample['predicted_brate']}\n")
                                f.write(f"Reward: {best_sample['average_reward']:.4f}\n")
            else:
                # Standard PyTorch generation
                for prompt_idx in range(len(prompts)):
                    question_result = {
                        "question_id": batch_idx * config.inference.batch_size + prompt_idx,
                        "prompt": prompts[prompt_idx],
                        "ground_truth_brate": brates[prompt_idx],
                        "ground_truth_brate_std": brate_stds[prompt_idx],
                        "samples": []
                    }
                    
                    # Generate multiple samples for this prompt
                    completions = []
                    for sample_idx in range(config.inference.num_samples_per_question):
                        inputs = tokenizer(prompts[prompt_idx], return_tensors="pt").to(model.device)
                        with torch.no_grad():
                            output_ids = model.generate(
                                **inputs,
                                do_sample=True,
                                max_new_tokens=config.inference.max_new_tokens,
                                temperature=config.inference.temperature
                            )
                        # Extract only the generated part
                        completion = tokenizer.decode(output_ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                        completions.append(completion)
                    
                    # Process format rewards in batch
                    format_rewards = format_reward_func(
                        completions, 
                        [brates[prompt_idx]] * len(completions),
                        global_step=f"inference-{batch_idx}-{prompt_idx}"
                    )
                    
                    # Process prediction rewards in batch
                    prediction_rewards = prediction_reward_func(
                        completions,
                        [brates[prompt_idx]] * len(completions),
                        [brate_stds[prompt_idx]] * len(completions),
                        global_step=f"inference-{batch_idx}-{prompt_idx}"
                    )
                    
                    # Extract predicted brates
                    predicted_brates = extract_predicted_brates(completions)
                    
                    # Calculate average rewards and create sample results
                    sample_rewards = []
                    for sample_idx, (completion, format_reward, prediction_reward, predicted_brate) in enumerate(
                        zip(completions, format_rewards, prediction_rewards, predicted_brates)
                    ):
                        average_reward = (format_reward + prediction_reward) / 2.0
                        sample_rewards.append(average_reward)
                        
                        sample_result = {
                            "sample_id": sample_idx,
                            "completion": completion,
                            "format_reward": format_reward,
                            "prediction_reward": prediction_reward,
                            "average_reward": average_reward,
                            "predicted_brate": predicted_brate
                        }
                        question_result["samples"].append(sample_result)
                    
                    # Calculate metrics
                    question_result["metrics"] = {
                        "mean_reward": sum(sample_rewards) / len(sample_rewards) if sample_rewards else 0.0,
                        "std_reward": torch.tensor(sample_rewards).std().item() if sample_rewards else 0.0,
                        "max_reward": max(sample_rewards) if sample_rewards else 0.0,
                        "min_reward": min(sample_rewards) if sample_rewards else 0.0,
                        "num_valid_predictions": sum(1 for brate in predicted_brates if brate is not None)
                    }
                    
                    total_reward += question_result["metrics"]["mean_reward"]
                    total_samples += 1
                    
                    # Save results
                    if config.inference.save_results:
                        all_results.append(question_result)
                        if results_file:
                            with open(results_file, "a", encoding="utf-8") as f:
                                f.write(json.dumps(question_result) + "\n")
                    
                    # Log samples
                    if random.random() < config.logging.log_sample_rate:
                        best_sample = max(question_result["samples"],
                                        key=lambda x: x["average_reward"])
                        if best_sample["average_reward"] > 0.9:
                            log_file = os.path.join(output_dir, "successful_samples.txt")
                            with open(log_file, "a", encoding="utf-8") as f:
                                f.write(f"\n\n===Question {question_result['question_id']}===\n")
                                f.write(f"Ground truth bRate: {question_result['ground_truth_brate']}\n")
                                f.write(f"Best sample (id={best_sample['sample_id']}):\n")
                                f.write(f"Completion: {best_sample['completion']}\n")
                                f.write(f"Predicted bRate: {best_sample['predicted_brate']}\n")
                                f.write(f"Reward: {best_sample['average_reward']:.4f}\n")
            
            # Log progress
            if not use_tqdm:
                logger.info(f"Batch {batch_idx+1}/{len(dataloader)}: "
                          f"Processed {len(prompts)} questions with "
                          f"{config.inference.num_samples_per_question} samples each")
            
        except Exception as e:
            logger.error(f"Error processing batch {batch_idx}: {str(e)}")
            logger.error(traceback.format_exc())
            continue
    
    # Restore original logging levels
    if config.vllm.enabled:
        vllm_logger.setLevel(original_vllm_level)
    httpx_logger.setLevel(original_httpx_level)
    
    # Calculate final metrics
    avg_reward = total_reward / total_samples if total_samples > 0 else 0.0
    
    # Save summary results
    summary = {
        "avg_reward": avg_reward,
        "total_samples": total_samples,
        "dataset": config.dataset.id_or_path,
        "model": config.model.name_or_path,
        "timestamp": datetime.now().strftime("%Y%m%d%H%M%S"),
        "config": {
            "model": vars(config.model),
            "inference": vars(config.inference),
            "vllm": vars(config.vllm),
            "dataset": vars(config.dataset),
            "logging": vars(config.logging)
        }
    }
    
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Evaluation complete. Average reward: {avg_reward:.4f}")
    logger.info(f"Results saved to {output_dir}")
    
    return avg_reward, all_results

def is_checkpoint_evaluation_complete(checkpoint_output_dir: str) -> bool:
    """
    Check if a checkpoint evaluation is complete by verifying the summary.json exists
    and contains the expected fields.
    """
    summary_path = os.path.join(checkpoint_output_dir, "summary.json")
    if not os.path.exists(summary_path):
        return False
    
    try:
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            # Check for essential fields
            required_fields = ['avg_reward', 'total_samples', 'dataset', 'model']
            return all(field in summary for field in required_fields)
    except:
        return False

def get_completed_checkpoints(output_dir: str, logger: logging.Logger) -> Dict[int, str]:
    """
    Get a dictionary of completed checkpoint evaluations.
    Args:
        output_dir: Directory containing checkpoint evaluations
        logger: Logger instance for logging messages
    Returns: Dict[step_number, output_directory]
    """
    completed_checkpoints = {}
    
    # Look for checkpoint directories
    for item in os.listdir(output_dir):
        if item.startswith('checkpoint_'):
            try:
                step = int(item.split('_')[1])
                checkpoint_dir = os.path.join(output_dir, item)
                
                # Get the latest evaluation if multiple exist
                timestamps = [d for d in os.listdir(checkpoint_dir) 
                            if os.path.isdir(os.path.join(checkpoint_dir, d))]
                if timestamps:
                    latest_dir = os.path.join(checkpoint_dir, max(timestamps))
                    if is_checkpoint_evaluation_complete(latest_dir):
                        completed_checkpoints[step] = latest_dir
                    else:
                        # Remove incomplete evaluation directory
                        logger.warning(f"Removing incomplete evaluation directory: {latest_dir}")
                        shutil.rmtree(latest_dir)
            except (ValueError, IndexError):
                continue
    
    return completed_checkpoints

def evaluate_model(config: Config, logger: logging.Logger):
    """Main evaluation function supporting both base model and checkpoint evaluation"""
    
    if config.evaluation.evaluate_type == "base_model":
        # Single model evaluation
        logger.info(f"Evaluating base model: {config.model.name_or_path}")
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        output_dir = os.path.join(config.inference.output_dir, "base_model", timestamp)
        return _evaluate_single_model(config, logger, output_dir)
    
    elif config.evaluation.evaluate_type == "checkpoint":
        if not config.evaluation.checkpoint_dir:
            raise ValueError("checkpoint_dir must be specified for checkpoint evaluation")
        
        # Ensure base output directory exists (used to track completed evaluations)
        os.makedirs(config.inference.output_dir, exist_ok=True)

        # Get completed checkpoint evaluations
        completed_checkpoints = get_completed_checkpoints(config.inference.output_dir, logger)
        logger.info(f"Found {len(completed_checkpoints)} completed checkpoint evaluations")

        # Ensure base model (step 0) is evaluated as well
        if 0 not in completed_checkpoints:
            logger.info("Evaluating base model as step 0")
            base_config = copy.deepcopy(config)
            # Use backbone model only; do not set adapter dir
            base_config.inference.checkpoint_model_dir = None
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            base_output_dir = os.path.join(config.inference.output_dir, "checkpoint_0", timestamp)
            try:
                _evaluate_single_model(base_config, logger, base_output_dir)
                completed_checkpoints[0] = base_output_dir
            except Exception as e:
                logger.error(f"Error evaluating base model (step 0): {str(e)}")
                logger.error(traceback.format_exc())
        
        # Get all checkpoint directories
        checkpoint_dirs = []
        for item in os.listdir(config.evaluation.checkpoint_dir):
            full_path = os.path.join(config.evaluation.checkpoint_dir, item)
            if not os.path.isdir(full_path):
                continue
            # Accept both 'checkpoint-' and 'checkpoint_' naming styles
            if item.startswith('checkpoint-') or item.startswith('checkpoint_'):
                try:
                    step = int(item.split('-')[1] if '-' in item else item.split('_')[1])
                    # Skip if already evaluated
                    if step not in completed_checkpoints:
                        checkpoint_dirs.append((step, full_path))
                except (IndexError, ValueError):
                    logger.warning(f"Skipping invalid checkpoint directory: {item}")
        
        # Sort by step number and take the most recent ones if max_checkpoints is specified
        checkpoint_dirs.sort(key=lambda x: x[0])
        # Cap to max_checkpoints if specified
        max_ckpt = config.evaluation.max_checkpoints or 0
        if max_ckpt > 0:
            checkpoint_dirs = checkpoint_dirs[-max_ckpt:]
        
        logger.info(f"Found {len(checkpoint_dirs)} new checkpoints to evaluate")
        
        # Evaluate each checkpoint
        all_results = []
        
        # First, load existing results
        for step, output_dir in completed_checkpoints.items():
            with open(os.path.join(output_dir, "summary.json"), 'r') as f:
                summary = json.load(f)
            all_results.append({
                "step": step,
                "checkpoint_dir": summary["model"],
                "reward": summary["avg_reward"],
                "output_dir": output_dir
            })
        
        # Then evaluate new checkpoints
        for step, checkpoint_dir in checkpoint_dirs:
            logger.info(f"Evaluating checkpoint at step {step}")
            
            # Create a new config for this checkpoint
            checkpoint_config = copy.deepcopy(config)
            # Keep base model path; use adapter/step dir via inference.checkpoint_model_dir
            checkpoint_config.inference.checkpoint_model_dir = checkpoint_dir
            
            # Define output directory for this checkpoint
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            output_dir = os.path.join(config.inference.output_dir, f"checkpoint_{step}", timestamp)
            
            try:
                reward, results = _evaluate_single_model(checkpoint_config, logger, output_dir)
                all_results.append({
                    "step": step,
                    "checkpoint_dir": checkpoint_dir,
                    "reward": reward,
                    "results": results,
                    "output_dir": output_dir
                })
            except Exception as e:
                logger.error(f"Error evaluating checkpoint at step {step}: {str(e)}")
                logger.error(traceback.format_exc())
                # Clean up failed evaluation directory
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                continue
        
        # Sort all results by step number
        all_results.sort(key=lambda x: x["step"])
        
        # Save summary of all checkpoint evaluations
        summary_path = os.path.join(config.inference.output_dir, "checkpoint_evaluation_summary.json")
        summary = {
            "evaluation_type": "checkpoint",
            "checkpoint_dir": config.evaluation.checkpoint_dir,
            "num_checkpoints_evaluated": len(all_results),
            "checkpoints": [{
                "step": r["step"],
                "reward": r["reward"],
                "checkpoint_dir": r["checkpoint_dir"],
                "output_dir": r["output_dir"]
            } for r in all_results]
        }
        
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Checkpoint evaluation complete. Summary saved to {summary_path}")
        return all_results
    
    else:
        raise ValueError(f"Unknown evaluation type: {config.evaluation.evaluate_type}")

def main():
    parser = HfArgumentParser([ConfigArguments])
    
    # Special handling for direct yaml file input
    import sys
    if len(sys.argv) == 2 and sys.argv[1].endswith('.yaml'):
        # If a single yaml file is provided directly, use it
        config = Config.from_yaml(sys.argv[1])
    else:
        # Otherwise parse arguments normally
        args, = parser.parse_args_into_dataclasses()
        config = Config.from_yaml(args.config)
    
    # Setup logging
    logger = setup_logging(config.logging)
    
    # Run evaluation
    evaluate_model(config, logger)

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()