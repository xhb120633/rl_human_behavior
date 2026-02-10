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
from datasets import load_dataset, concatenate_datasets
from torch.utils.data import DataLoader, Dataset
import traceback
import openai
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import shutil
import threading
import sys
import torch.distributed as dist
import gc
from collections import Counter, defaultdict

# Set multiprocessing start method to 'spawn' for CUDA compatibility
mp.set_start_method('spawn', force=True)

########################
# Custom dataclasses
########################
@dataclass
class ModelConfig:
    name_or_path: str
    tokenizer_name_or_path: Optional[str]
    torch_dtype: str
    trust_remote_code: bool = True
    model_revision: str = "main"

@dataclass
class InferenceConfig:
    batch_size: int
    num_samples_per_question: int
    max_new_tokens: int
    temperature: float
    save_results: bool
    output_dir: str
    top_p: float = 1.0
    top_k: int = 50
    checkpoint_results_dir: str = "./results/eval_results/GRPO"  # Default path for GRPO evaluation results
    analysis_mode: str = "base_model_with_injected_CoT"  # New parameter to specify analysis mode
    checkpoint_model_dir: str = "./runs/qwen-2.5-7b-r1-e13k-lora"  # Directory containing LoRA checkpoints
    max_thought_dropout: int = 7  # Maximum number of thoughts to drop in random mode
    thought_atoms_path: str = "./results/thought_atoms.json"  # Path to thought atoms file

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
class Config:
    model: ModelConfig
    inference: InferenceConfig
    vllm: VLLMConfig
    dataset: DatasetConfig
    logging: LoggingConfig

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**config_dict['model']),
            inference=InferenceConfig(**config_dict['inference']),
            vllm=VLLMConfig(**config_dict['vllm']),
            dataset=DatasetConfig(**config_dict['dataset']),
            logging=LoggingConfig(**config_dict['logging'])
        )
    
@dataclass
class ConfigArguments:
    """Arguments for configuration file path"""
    config: str = field(
        metadata={
            "help": "Path to the YAML configuration file"
        }
    )
    analysis_mode: str = field(
        default="base_model_with_injected_CoT",
        metadata={
            "help": "Analysis mode: 'base_model_with_injected_CoT' or 'GRPO_model_with_injected_CoT'"
        }
    )

########################
# Custom Dataset Class
########################
class AblationDataset(Dataset):
    """Custom dataset for ablation study that handles different modes."""
    def __init__(
        self, 
        examples, 
        cot_source_results, 
        thought_atoms_data=None, 
        mode="base_model_with_injected_CoT",
        max_thought_dropout=None
    ):
        self.examples = examples
        self.cot_source_results = cot_source_results
        self.thought_atoms_data = thought_atoms_data
        self.mode = mode
        self.max_thought_dropout = max_thought_dropout
        
        # For random mode, precompute all ablation combinations
        if mode == "random" and thought_atoms_data:
            # Group examples by question ID first
            question_groups = {}
            for example in examples:
                qid = str(example['problemId'])
                if qid in thought_atoms_data and qid in cot_source_results:
                    question_groups[qid] = example
            
            # Create ablation examples grouped by question
            self.ablation_examples = []
            for qid, example in question_groups.items():
                # Add all ablation levels for this question together
                question_ablations = []
                for num_to_drop in range(1, max_thought_dropout + 1):
                    question_ablations.append({
                        'example': example,
                        'num_to_drop': num_to_drop,
                        'qid': qid
                    })
                self.ablation_examples.extend(question_ablations)
            
            # Sort to ensure questions stay together
            self.ablation_examples.sort(key=lambda x: (x['qid'], x['num_to_drop']))
            self.examples = self.ablation_examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        if self.mode == "random":
            ablation_item = self.examples[idx]
            example = ablation_item['example']
            num_to_drop = ablation_item['num_to_drop']
            qid = str(example['problemId'])
            
            # Get thought atoms and CoT source
            question_atoms = self.thought_atoms_data[qid]
            cot_source = self.cot_source_results[qid]
            
            # Get the ablated CoT
            cot_text = remove_trailing_json_block(cot_source['reasoning_trace'])
            ablated_cot, dropped_atoms, atoms_in_cot = ablate_thoughts_with_atoms(
                cot_text,
                question_atoms,
                num_to_drop
            )
            
            return {
                'text': example['text'],
                'bRate': example['bRate'],
                'bRate_std': example.get('bRate_std', 0.0),
                'question_id': qid,
                'reasoning_trace': ablated_cot,
                'num_to_drop': num_to_drop,
                'dropped_atoms': dropped_atoms,
                'atoms_in_cot': atoms_in_cot
            }
        else:
            example = self.examples[idx]
            qid = str(example['problemId'])
            
            # Get CoT source
            cot_source = self.cot_source_results[qid]
            cot_text = remove_trailing_json_block(cot_source['reasoning_trace'])
            
            return {
                'text': example['text'],
                'bRate': example['bRate'],
                'bRate_std': example.get('bRate_std', 0.0),
                'question_id': qid,
                'reasoning_trace': cot_text
            }

########################
# Setup logging
########################
def setup_logging(config: LoggingConfig) -> logging.Logger:
    # Create a file handler
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"ablation_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logger = logging.getLogger(__name__)
    return logger

########################
# Helper functions
########################
def extract_reasoning_trace(completion: str) -> str:
    """Extract the reasoning trace (part before JSON) from a completion."""
    # Find the last occurrence of ```json
    json_start = completion.rfind("```json")
    if json_start == -1:
        return completion.strip()
    return completion[:json_start].strip()

def extract_prediction(completion: str) -> Dict[str, float]:
    """Extract the prediction from a completion."""
    # Find the JSON part
    json_match = re.search(r"```json\s*({[\s\S]*?})\s*```$", completion)
    if not json_match:
        return None
    
    try:
        prediction = json.loads(json_match.group(1))
        return prediction
    except json.JSONDecodeError:
        return None

def load_checkpoint_results(checkpoint_dir: str, specific_checkpoint: bool = False, logger: Optional[logging.Logger] = None) -> Dict[str, Dict]:
    """
    Load results from a checkpoint directory.
    Expected directory structure:
    For specific checkpoint: ./results/eval_results/GRPO/checkpoint_0/[timestamp]/detailed_results.jsonl
    For latest checkpoint: ./results/eval_results/GRPO/checkpoint_[step]/[timestamp]/detailed_results.jsonl
    
    Args:
        checkpoint_dir: Path to checkpoint directory
        specific_checkpoint: If True, use checkpoint_dir directly (it should already be the correct path)
        logger: Optional logger for logging messages
        
    Returns:
        Dictionary mapping question IDs to their results
    """
    results = {}
    
    if not specific_checkpoint:
        # Find the latest checkpoint directory
        checkpoint_dirs = [d for d in os.listdir(checkpoint_dir) 
                          if os.path.isdir(os.path.join(checkpoint_dir, d)) 
                          and d.startswith('checkpoint_')]
        if not checkpoint_dirs:
            raise ValueError(f"No checkpoint directories found in {checkpoint_dir}")
        
        # Sort by step number and get the latest
        latest_checkpoint = max(checkpoint_dirs, key=lambda x: int(x.split('_')[1]))
        checkpoint_dir = os.path.join(checkpoint_dir, latest_checkpoint)
        if logger:
            logger.info(f"Using latest checkpoint: {latest_checkpoint}")
    
    # Find the latest timestamp directory
    timestamp_dirs = [d for d in os.listdir(checkpoint_dir) 
                     if os.path.isdir(os.path.join(checkpoint_dir, d))]
    if not timestamp_dirs:
        raise ValueError(f"No timestamp directories found in {checkpoint_dir}")
    
    latest_timestamp = max(timestamp_dirs)
    results_dir = os.path.join(checkpoint_dir, latest_timestamp)
    
    # Load results file
    results_file = os.path.join(results_dir, "detailed_results.jsonl")
    if not os.path.exists(results_file):
        raise ValueError(f"Results file not found: {results_file}")
    
    with open(results_file, 'r') as f:
        for line in f:
            result = json.loads(line)
            question_id = str(result['question_id'])  # Convert to string for consistency
            
            # Find the best sample based on reward
            best_sample = max(result['samples'], key=lambda x: x['reward'])
            
            # Store the results with metadata from the best sample
            results[question_id] = {
                'reasoning_trace': extract_reasoning_trace(best_sample['completion']),
                'prediction': extract_prediction(best_sample['completion']),
                'metadata': best_sample['metadata']  # Metadata is inside the sample
            }
    
    if logger:
        logger.info(f"Loaded results for {len(results)} questions from {results_file}")
    return results

def generate_prompt(tokenizer, task_context, reasoning_trace, bRate, bRate_std):
    """Generate prompt with reasoning trace from checkpoint model."""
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
            "content": (
                f"{reasoning_trace}\n\n"
                "```json\n"
                "{\n"
                '  "option_A": '
            )
        }
    ]
    return {
        "prompt": tokenizer.apply_chat_template(r1_prefix, tokenize=False, continue_final_message=True),
        "bRate": bRate,
        "bRate_std": bRate_std,
    }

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
                rew += 0.5
            # component 2: first JSON should be after some reasoning
            first_pos = matches[0].start()
            if first_pos>=100:  # Reduced from 500 to 100
                rew += 0.5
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
                
                # Get option_B value, handling both percentage and decimal formats
                p_B = parsed_data.get("option_B", 0)
                if p_B > 1:  # If in percentage format (0-100)
                    p_B = p_B / 100
                
                # Calculate reward based on absolute error
                abs_err = abs(p_B - ans)
                rew = 1.0 - abs_err
                
                # Add bonus for valid format
                if "option_A" in parsed_data:
                    p_A = parsed_data["option_A"]
                    if p_A > 1:  # If in percentage format
                        p_A = p_A / 100
                    if abs(p_A + p_B - 1.0) <= 0.01:  # Sum should be close to 1
                        rew += 0.1  # Small bonus for valid format
                
            except Exception as e:
                # Log parsing errors for debugging
                if random.random() < 0.01:
                    os.makedirs("completion_samples", exist_ok=True)
                    log_file = os.path.join("completion_samples", "parsing_errors.txt")
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(f"\n\n========At step {global_step}===========\n")
                        f.write(f"Error: {str(e)}\n")
                        f.write("Full Completion:\n")
                        f.write(resp + "\n")
                        if matches:
                            f.write(f"Extracted JSON: {matches[0].group(1)}\n")
        
        rewards.append(rew)

        # Log successful predictions
        if random.random() < 0.01 and rew > 0.8:  # Log high-reward cases
            os.makedirs("completion_samples", exist_ok=True)
            log_file = os.path.join("completion_samples", "successful_predictions.txt")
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
                f.write(f"Assigned Reward: {rew:.4f}\n")

    return rewards

def watchdog_timer(timeout_minutes=60):
    """Watchdog timer to force exit if initialization takes too long."""
    def timer():
        time.sleep(timeout_minutes * 60)
        logger = logging.getLogger(__name__)
        logger.error(f"Initialization timed out after {timeout_minutes} minutes. Forcing exit.")
        os._exit(1)  # Force exit the process
    
    timer_thread = threading.Thread(target=timer)
    timer_thread.daemon = True
    timer_thread.start()
    return timer_thread

def find_latest_checkpoint(checkpoint_dir: str) -> str:
    """
    Find the latest checkpoint in the given directory based on step number.
    Handles checkpoint directories like 'checkpoint-1000', 'checkpoint-1200', etc.
    This is for model checkpoints, not results.
    
    Args:
        checkpoint_dir: Directory containing checkpoint folders
        
    Returns:
        Path to the latest checkpoint directory
    """
    # Find all checkpoint directories
    checkpoint_dirs = [d for d in os.listdir(checkpoint_dir) 
                      if os.path.isdir(os.path.join(checkpoint_dir, d)) 
                      and d.startswith('checkpoint-')]
    
    if not checkpoint_dirs:
        raise ValueError(f"No checkpoint directories found in {checkpoint_dir}")
    
    # Extract step numbers and find the maximum
    steps = [int(d.split('-')[1]) for d in checkpoint_dirs]
    max_step = max(steps)
    latest_checkpoint = f"checkpoint-{max_step}"
    
    return os.path.join(checkpoint_dir, latest_checkpoint)

def cleanup():
    """Cleanup function to properly close distributed training resources."""
    if dist.is_initialized():
        dist.destroy_process_group()
    torch.cuda.empty_cache()
    gc.collect()

def parse_thoughts(cot_text: str) -> List[str]:
    """Parse a CoT text into individual thoughts."""
    # Split by numbered points or newlines
    thoughts = []
    current_thought = []
    
    for line in cot_text.split('\n'):
        line = line.strip()
        if not line:
            if current_thought:
                thoughts.append(' '.join(current_thought))
                current_thought = []
            continue
            
        # Check if line starts with a number or bullet point
        if re.match(r'^\d+\.|^[•\-\*]', line):
            if current_thought:
                thoughts.append(' '.join(current_thought))
            current_thought = [line]
        else:
            current_thought.append(line)
    
    # Add the last thought if exists
    if current_thought:
        thoughts.append(' '.join(current_thought))
    
    return thoughts

def ablate_thoughts_with_atoms(cot_text: str, thought_atoms: List[str], num_to_drop: int) -> tuple[str, List[str], List[str]]:
    """Remove selected thoughts from CoT based on thought atoms.
    
    Returns:
        tuple: (remaining_cot, atoms_to_drop, atoms_in_cot)
    """
    if num_to_drop >= len(thought_atoms):
        return "", [], []
    
    # Find which atoms actually appear in the CoT
    atoms_in_cot = [atom for atom in thought_atoms if atom in cot_text]
    
    if num_to_drop >= len(atoms_in_cot):
        return "", atoms_in_cot, atoms_in_cot
    
    # Randomly select thought atoms to drop from those that appear in the CoT
    indices_to_drop = set(random.sample(range(len(atoms_in_cot)), num_to_drop))
    atoms_to_drop = [atoms_in_cot[i] for i in indices_to_drop]
    
    # Remove selected thoughts from CoT
    remaining_cot = cot_text
    for thought in atoms_to_drop:
        remaining_cot = remaining_cot.replace(thought, "").strip()
    
    return remaining_cot, atoms_to_drop, atoms_in_cot

class CleaningStats:
    """Class to track statistics about cleaning process"""
    def __init__(self):
        self.total_completions = 0
        self.completions_with_json = 0
        self.completions_with_final_estimates = 0
        self.total_thoughts = 0
        self.removed_thoughts = 0
        self.final_estimate_patterns_found = defaultdict(int)

    def report(self) -> str:
        """Generate a report of cleaning statistics"""
        report = [
            "\n=== CoT Cleaning Statistics ===",
            f"Total completions processed: {self.total_completions}",
            f"Completions containing JSON: {self.completions_with_json} ({self.completions_with_json/self.total_completions*100:.1f}%)",
            f"Completions with final estimates: {self.completions_with_final_estimates} ({self.completions_with_final_estimates/self.total_completions*100:.1f}%)",
            f"Total thoughts extracted: {self.total_thoughts}",
            f"Thoughts removed: {self.removed_thoughts} ({self.removed_thoughts/self.total_thoughts*100:.1f}%)",
            "\nFinal estimate patterns found:"
        ]
        for pattern, count in self.final_estimate_patterns_found.items():
            report.append(f"  - {pattern}: {count}")
        return "\n".join(report)

def remove_trailing_json_block(text):
    """Remove trailing JSON block (```json ... ``` or { ... }) at the end of the text."""
    text = re.sub(r"```json\s*({[\s\S]*?})\s*```\s*$", "", text, flags=re.MULTILINE|re.IGNORECASE).strip()
    text = re.sub(r"\{[\s\S]*?\}\s*$", "", text).strip()
    return text

def clean_completion(completion: str) -> str:
    """
    Clean a completion by removing the JSON prediction part.
    """
    # Remove JSON part if it exists
    json_pattern = r"```json\s*({[\s\S]*?})\s*```"
    completion = re.sub(json_pattern, "", completion).strip()
    return completion

def load_thought_atoms(thought_atoms_path: str, latest_checkpoint_results: Dict[str, Any], logger: logging.Logger) -> Dict[str, List[str]]:
    """Load thought atoms and filter to only include those from the latest checkpoint.
    
    Args:
        thought_atoms_path: Path to thought atoms file
        latest_checkpoint_results: Results from the latest checkpoint
        logger: Logger for debug messages
        
    Returns:
        Dictionary mapping question IDs to their thought atoms from latest checkpoint
    """
    thought_atoms_data = defaultdict(list)
    filtered_atoms = defaultdict(list)
    
    # First load all thought atoms
    with open(thought_atoms_path, 'r') as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                qid = str(obj['question_id'])
                thought_atoms_data[qid].append(obj['content'])
    
    # Filter to only include atoms that appear in latest checkpoint's CoT
    for qid, atoms in thought_atoms_data.items():
        if qid in latest_checkpoint_results:
            cot_text = latest_checkpoint_results[qid]['reasoning_trace']
            # Only keep atoms that appear in the latest checkpoint's CoT
            filtered_atoms[qid] = [atom for atom in atoms if atom in cot_text]
            if len(filtered_atoms[qid]) != len(atoms):
                logger.info(f"Question {qid}: Filtered {len(atoms) - len(filtered_atoms[qid])} atoms not in latest checkpoint")
    
    return filtered_atoms

def evaluate_model(config: Config, logger: logging.Logger):
    """Main evaluation function for ablation study."""
    try:
        logger.info(f"Starting ablation study with base model: {config.model.name_or_path}")
        logger.info(f"Analysis mode: {config.inference.analysis_mode}")
        
        # Start watchdog timer
        watchdog = watchdog_timer(timeout_minutes=120)
        
        # Create output directory with analysis mode
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        base_output_dir = os.path.join(
            config.inference.output_dir, 
            "ablation", 
            config.inference.analysis_mode,
            timestamp
        )
        os.makedirs(base_output_dir, exist_ok=True)
        
        # For random mode, create subdirectories for each number of dropped thoughts
        if config.inference.analysis_mode == "random":
            ablation_dirs = {}
            for num_dropped in range(1, config.inference.max_thought_dropout + 1):
                dir_path = os.path.join(base_output_dir, f"drop_{num_dropped}_thoughts")
                os.makedirs(dir_path, exist_ok=True)
                ablation_dirs[num_dropped] = dir_path
        else:
            results_file = os.path.join(base_output_dir, "detailed_results.jsonl") if config.inference.save_results else None
        
        # Load dataset
        logger.info(f"Loading dataset: {config.dataset.id_or_path}")
        raw_dataset = load_dataset(config.dataset.id_or_path, split=config.dataset.split)
        logger.info(f"Loaded {len(raw_dataset)} examples from dataset")
        
        # Load checkpoint results
        logger.info(f"Loading checkpoint results from: {config.inference.checkpoint_results_dir}")
        
        # Load step 0 results (base model)
        step0_dir = os.path.join(config.inference.checkpoint_results_dir, "checkpoint_0")
        if not os.path.exists(step0_dir):
            raise ValueError(f"Step 0 checkpoint not found in {config.inference.checkpoint_results_dir}")
        logger.info("Loading checkpoint_0 results (base model)")
        step0_results = load_checkpoint_results(step0_dir, specific_checkpoint=True, logger=logger)
        
        # Load latest checkpoint results (GRPO model)
        logger.info("Loading latest checkpoint results (GRPO model)")
        latest_results = load_checkpoint_results(config.inference.checkpoint_results_dir, logger=logger)
        
        # Filter dataset to keep only questions with matching bRate
        logger.info("Filtering dataset for matching bRate values...")
        filtered_dataset = []
        seen_questions = set()
        
        # First, group dataset examples by problemId
        problem_id_groups = {}
        for example in raw_dataset:
            problem_id = str(example['problemId'])
            if problem_id not in problem_id_groups:
                problem_id_groups[problem_id] = []
            problem_id_groups[problem_id].append(example)
        
        # Determine which checkpoint results to use based on analysis mode
        if config.inference.analysis_mode == "GRPO_model_with_injected_CoT":
            # For GRPO model, use base model's human_brate
            checkpoint_results = step0_results
            logger.info("Using base model's human_brate for matching")
        else:
            # For base model or random mode, use GRPO model's human_brate
            checkpoint_results = latest_results
            logger.info("Using GRPO model's human_brate for matching")
        
        # Process all problemIDs
        for problem_id, examples in problem_id_groups.items():
            # If it's a unique question (no duplicates), keep it
            if len(examples) == 1:
                filtered_dataset.extend(examples)
                seen_questions.add(problem_id)
                continue
            
            # For duplicate questions, check if they match our human_brate
            if problem_id in checkpoint_results:
                # Get human_brate from the relevant checkpoint
                human_brate = checkpoint_results[problem_id]['metadata']['human_brate']
                
                # Find examples that match the human_brate
                matching_examples = []
                for example in examples:
                    dataset_brate = example['bRate']
                    
                    # Convert to string with fixed precision for comparison
                    dataset_brate_str = f"{dataset_brate:.4f}"
                    human_brate_str = f"{human_brate:.4f}"
                    
                    # Compare string representations to avoid floating-point precision issues
                    if dataset_brate_str == human_brate_str:
                        matching_examples.append(example)
                
                if matching_examples:
                    # Randomly select one example if multiple matches found
                    selected_example = random.choice(matching_examples)
                    filtered_dataset.append(selected_example)
                    seen_questions.add(problem_id)
                    if len(matching_examples) > 1:
                        logger.info(f"ProblemID {problem_id}: Found {len(matching_examples)} matches, randomly selected one")
                else:
                    logger.warning(f"No matching bRate found for duplicate problemID {problem_id}")
            else:
                logger.warning(f"ProblemID {problem_id} not found in checkpoint results")
        
        logger.info(f"Filtered dataset from {len(raw_dataset)} to {len(filtered_dataset)} examples")
        raw_dataset = filtered_dataset
        
        # Initialize tokenizer first
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.name_or_path,
            trust_remote_code=config.model.trust_remote_code,
            revision=config.model.model_revision
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # For random mode, load thought atoms
        if config.inference.analysis_mode == "random":
            logger.info("Loading thought atoms for random ablation")
            thought_atoms_data = load_thought_atoms(
                config.inference.thought_atoms_path,
                latest_results,  # Use latest checkpoint results for filtering
                logger
            )
            logger.info(f"Loaded thought atoms for {len(thought_atoms_data)} questions")
        
        # Determine which results to use for CoT injection based on analysis mode
        if config.inference.analysis_mode == "GRPO_model_with_injected_CoT":
            # For GRPO model, inject base model's CoT
            cot_source_results = step0_results
            logger.info("Using base model's CoT for injection")
        elif config.inference.analysis_mode == "random":
            # For random mode, use latest results and thought atoms
            cot_source_results = latest_results
            logger.info("Using GRPO model's CoT with random thought ablation")
        else:  # base_model_with_injected_CoT
            # For base model, inject GRPO model's CoT
            cot_source_results = latest_results
            logger.info("Using GRPO model's CoT for injection")
        
        # Load and merge LoRA weights if using GRPO model
        model_path = config.model.name_or_path
        if config.inference.analysis_mode in ["GRPO_model_with_injected_CoT", "random"]:
            latest_checkpoint = find_latest_checkpoint(config.inference.checkpoint_model_dir)
            logger.info(f"Loading LoRA model from: {latest_checkpoint}")
            
            # Load base model and LoRA weights
            from peft import PeftModel
            base_model = AutoModelForCausalLM.from_pretrained(
                config.model.name_or_path,
                torch_dtype=getattr(torch, config.model.torch_dtype),
                device_map="auto",
                trust_remote_code=config.model.trust_remote_code,
                revision=config.model.model_revision
            )
            lora_model = PeftModel.from_pretrained(base_model, latest_checkpoint)
            merged_model = lora_model.merge_and_unload()
            
            # Save merged model temporarily
            merged_model_path = "outputs/merged_lora_model"
            shutil.rmtree(merged_model_path, ignore_errors=True)
            os.makedirs(merged_model_path, exist_ok=True)
            merged_model.save_pretrained(merged_model_path)
            
            # Save the tokenizer in the merged model directory
            tokenizer.save_pretrained(merged_model_path)
            
            # Clean up to save memory
            del base_model
            del lora_model
            del merged_model
            torch.cuda.empty_cache()
            
            model_path = merged_model_path
        
        # Initialize model based on analysis mode
        if config.vllm.enabled:
            try:
                from vllm import LLM, SamplingParams
                import logging as vllm_logging
                
                vllm_logger = logging.getLogger("vllm")
                original_vllm_level = vllm_logger.level
                vllm_logger.setLevel(logging.WARNING)
                
                tensor_parallel_size = (config.vllm.tensor_parallel_size or 
                                      torch.cuda.device_count())
                
                logger.info(f"Initializing vLLM with {tensor_parallel_size} GPUs")
                model = LLM(
                    model=model_path,
                    tensor_parallel_size=tensor_parallel_size,
                    gpu_memory_utilization=config.vllm.gpu_memory_utilization,
                    max_num_batched_tokens=config.vllm.max_num_batched_tokens,
                    max_num_seqs=config.vllm.max_num_seqs,
                    enforce_eager=config.vllm.enforce_eager,
                    trust_remote_code=config.model.trust_remote_code,
                    disable_log_stats=True
                )
                
                sampling_params = SamplingParams(
                    n=config.inference.num_samples_per_question,
                    temperature=config.inference.temperature,
                    top_p=config.inference.top_p,
                    top_k=config.inference.top_k,
                    max_tokens=config.inference.max_new_tokens
                )
                
            except ImportError:
                logger.error("vLLM not installed. Please install vLLM for multi-GPU inference.")
                raise
        else:
            logger.info("Using standard PyTorch model")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=getattr(torch, config.model.torch_dtype),
                device_map="auto",
                trust_remote_code=config.model.trust_remote_code,
                revision=config.model.model_revision
            )
            model.eval()
            
        # Process the dataset and run inference
        logger.info("Starting inference...")
        total_samples = 0
        total_reward = 0
        
        # Create dataset and dataloader
        dataset = AblationDataset(
            examples=raw_dataset,
            cot_source_results=cot_source_results,
            thought_atoms_data=thought_atoms_data if config.inference.analysis_mode == "random" else None,
            mode=config.inference.analysis_mode,
            max_thought_dropout=config.inference.max_thought_dropout
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=config.inference.batch_size,
            shuffle=False,
            collate_fn=lambda batch: {
                k: [item[k] for item in batch] for k in batch[0].keys()
            }
        )
        
        # Try to use tqdm for progress tracking
        try:
            from tqdm import tqdm
            dataloader = tqdm(dataloader, desc="Processing batches")
        except ImportError:
            pass
        
        # Process batches
        for batch in dataloader:
            try:
                # Generate prompts for the batch
                batch_prompts = []
                for i in range(len(batch['text'])):
                    prompt_data = generate_prompt(
                        tokenizer=tokenizer,
                        task_context=batch['text'][i],
                        reasoning_trace=batch['reasoning_trace'][i],
                        bRate=batch['bRate'][i],
                        bRate_std=batch['bRate_std'][i]
                    )
                    batch_prompts.append(prompt_data["prompt"])
                
                # Run inference
                if config.vllm.enabled:
                    outputs = model.generate(batch_prompts, sampling_params)
                    completions = [output.outputs[0].text for output in outputs]
                else:
                    inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=config.inference.max_new_tokens,
                            temperature=config.inference.temperature,
                            top_p=config.inference.top_p,
                            top_k=config.inference.top_k,
                            num_return_sequences=1,  # Process one completion per prompt for efficiency
                            do_sample=True
                        )
                    completions = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                
                # Process completions
                for i, completion in enumerate(completions):
                    # Calculate rewards
                    format_reward = format_reward_func([completion], [batch['bRate'][i]])[0]
                    prediction_reward = prediction_reward_func([completion], [batch['bRate'][i]], [batch['bRate_std'][i]])[0]
                    
                    # Create result dictionary
                    result = {
                        "question_id": batch['question_id'][i],
                        "text": batch['text'][i],
                        "injected_cot": batch['reasoning_trace'][i],
                        "completion": completion,
                        "completion_reasoning": extract_reasoning_trace(completion),
                        "completion_prediction": extract_prediction(completion),
                        "bRate": batch['bRate'][i],
                        "bRate_std": batch['bRate_std'][i],
                        "format_reward": format_reward,
                        "prediction_reward": prediction_reward
                    }
                    
                    # Add mode-specific fields
                    if config.inference.analysis_mode == "random":
                        result.update({
                            "num_dropped_thoughts": batch['num_to_drop'][i],
                            "dropped_thoughts": batch['dropped_atoms'][i],
                            "total_thoughts": len(batch['atoms_in_cot'][i]),
                            "remaining_thoughts": len(batch['atoms_in_cot'][i]) - batch['num_to_drop'][i]
                        })
                    
                    # Save result
                    if config.inference.save_results:
                        output_dir = base_output_dir
                        if config.inference.analysis_mode == "random":
                            output_dir = os.path.join(base_output_dir, f"drop_{batch['num_to_drop'][i]}_thoughts")
                        
                        results_file = os.path.join(output_dir, "detailed_results.jsonl")
                        with open(results_file, "a") as f:
                            json.dump(result, f)
                            f.write("\n")
                    
                    total_reward += format_reward + prediction_reward
                    total_samples += 1
                
                # Log progress
                if not isinstance(dataloader, tqdm):
                    logger.info(f"Processed batch of {len(batch['text'])} examples. "
                              f"Total samples: {total_samples}")
                
            except Exception as e:
                logger.error(f"Error processing batch: {str(e)}")
                logger.error(traceback.format_exc())
                continue
        
        # Log final statistics
        if total_samples > 0:
            logger.info(f"Completed inference. Total samples: {total_samples}")
            logger.info(f"Average reward: {total_reward/total_samples:.4f}")
        else:
            logger.warning("No samples were processed during inference.")
            
        logger.info("Inference completed successfully")
    except Exception as e:
        logger.error(f"Error in evaluate_model: {str(e)}")
        logger.error(traceback.format_exc())
        raise
    finally:
        cleanup()  # Ensure cleanup is called even if there's an error

def main():
    try:
        parser = HfArgumentParser([ConfigArguments])
        
        # Special handling for direct yaml file input
        if len(sys.argv) == 2 and sys.argv[1].endswith('.yaml'):
            # If a single yaml file is provided directly, use it
            config = Config.from_yaml(sys.argv[1])
        else:
            # Otherwise parse arguments normally
            args, = parser.parse_args_into_dataclasses()
            config = Config.from_yaml(args.config)
            # Override analysis mode from command line if provided
            if args.analysis_mode:
                config.inference.analysis_mode = args.analysis_mode
        
        # Setup logging
        logger = setup_logging(config.logging)
        
        # Run evaluation
        evaluate_model(config, logger)
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")
        logger.error(traceback.format_exc())
        raise
    finally:
        cleanup()  # Ensure cleanup is called even if there's an error

if __name__ == "__main__":
    main() 