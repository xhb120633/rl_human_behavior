import os
import json
import random
from datasets import load_dataset
import logging
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import re
from thought_extraction import RulesBank

class CleaningStats:
    """Class to track statistics about cleaning process"""
    def __init__(self):
        self.total_completions = 0
        self.completions_with_json = 0
        self.completions_with_final_estimates = 0
        self.total_thoughts = 0
        self.removed_thoughts = 0
        self.final_estimate_patterns_found = defaultdict(int)
        self.kept_thoughts = 0
        self.json_phrases_removed = 0  # New counter for JSON phrases

    def report(self) -> str:
        """Generate a report of cleaning statistics"""
        report = [
            "\n=== CoT Cleaning Statistics ===",
            f"Total completions processed: {self.total_completions}",
            f"Completions containing JSON: {self.completions_with_json} ({self.completions_with_json/self.total_completions*100:.1f}%)",
            f"Completions with final estimates headline removed: {self.final_estimate_patterns_found['final_estimate_headline']}",
            f"Completions with atoms mentioning JSON removed: {self.final_estimate_patterns_found['json']}",
            f"JSON phrases removed: {self.json_phrases_removed}",  # New statistic
            f"Total thoughts extracted: {self.total_thoughts}",
            f"Thoughts removed: {self.removed_thoughts} ({(self.removed_thoughts/self.total_thoughts*100) if self.total_thoughts else 0:.1f}%)",
            f"Thoughts kept: {self.kept_thoughts} ({(self.kept_thoughts/self.total_thoughts*100) if self.total_thoughts else 0:.1f}%)",
            "\nRemoval reasons:"
        ]
        for pattern, count in self.final_estimate_patterns_found.items():
            report.append(f"  - {pattern}: {count}")
        return "\n".join(report)

def clean_completion(completion: str, stats: Optional[CleaningStats] = None) -> str:
    """
    Only remove the trailing JSON block (```json ... ``` or { ... }) at the end of the completion.
    Keep everything else unchanged.
    """
    if stats:
        stats.total_completions += 1
        if re.search(r"```json[\s\S]*?```", completion, flags=re.IGNORECASE) or re.search(r"\{[\s\S]*?\}", completion):
            stats.completions_with_json += 1

    # Remove trailing JSON block at the end
    cleaned = re.sub(r"```json\s*({[\s\S]*?})\s*```[\s\n]*$", "", completion, flags=re.MULTILINE|re.IGNORECASE).strip()
    cleaned = re.sub(r"\{[\s\S]*?\}[\s\n]*$", "", cleaned).strip()

    # Remove JSON-related phrases (case insensitive)
    json_phrases = [
        r'\bjson\s+output\b',
        r'\bjson\s+format\b',
        r'\boutput\s+in\s+json\b',
        r'\bformat\s+in\s+json\b'
    ]
    for phrase in json_phrases:
        matches = re.finditer(phrase, cleaned, re.IGNORECASE)
        if stats:
            stats.json_phrases_removed += len(list(matches))
        cleaned = re.sub(phrase, '', cleaned, flags=re.IGNORECASE)

    return cleaned

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_checkpoint_results(results_dir: str, specific_checkpoint: bool = False, logger: Optional[logging.Logger] = None, stats: Optional[CleaningStats] = None) -> Dict[str, Dict]:
    """
    Load results from a checkpoint directory.
    Expected directory structure:
    For specific checkpoint: ./results/eval_results/GRPO/checkpoint_0/[timestamp]/detailed_results.jsonl
    For latest checkpoint: ./results/eval_results/GRPO/checkpoint_[step]/[timestamp]/detailed_results.jsonl
    
    Args:
        results_dir: Path to checkpoint directory
        specific_checkpoint: If True, use checkpoint_dir directly (it should already be the correct path)
        logger: Optional logger for logging messages
        stats: Optional CleaningStats object to track cleaning statistics
        
    Returns:
        Dictionary mapping question IDs to their results
    """
    results = {}
    
    if not specific_checkpoint:
        # Find the latest checkpoint directory
        checkpoint_dirs = [d for d in os.listdir(results_dir) 
                          if os.path.isdir(os.path.join(results_dir, d)) 
                          and d.startswith('checkpoint_')]
        if not checkpoint_dirs:
            raise ValueError(f"No checkpoint directories found in {results_dir}")
        
        # Sort by step number and get the latest
        latest_checkpoint = max(checkpoint_dirs, key=lambda x: int(x.split('_')[1]))
        results_dir = os.path.join(results_dir, latest_checkpoint)
        if logger:
            logger.info(f"Using latest checkpoint: {latest_checkpoint}")
    
    # Find the latest timestamp directory
    timestamp_dirs = [d for d in os.listdir(results_dir) 
                     if os.path.isdir(os.path.join(results_dir, d))]
    if not timestamp_dirs:
        raise ValueError(f"No timestamp directories found in {results_dir}")
    
    latest_timestamp = max(timestamp_dirs)
    results_dir = os.path.join(results_dir, latest_timestamp)
    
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
                'reasoning_trace': clean_completion(best_sample['completion'], stats),
                'prediction': best_sample['completion'].split('\n')[-1].strip(),
                'metadata': best_sample['metadata']  # Metadata is inside the sample
            }
    
    if logger:
        logger.info(f"Loaded results for {len(results)} questions from {results_file}")
    return results

# Paths (adapt as needed)
dataset_path = "xhb120633/choice_13k"
dataset_split = "test"
base_checkpoint_dir = "./results/eval_results/GRPO/checkpoint_0"
grpo_checkpoint_dir = "./results/eval_results/GRPO"  # Will auto-select latest
output_path = "./results/eval_results/CoT_human_validation.jsonl"

# Load dataset
raw_dataset = load_dataset(dataset_path, split=dataset_split)
problem_id_to_context = {str(ex['problemId']): ex['text'] for ex in raw_dataset}

# Initialize cleaning statistics
cleaning_stats = CleaningStats()

# Load checkpoint results
base_results = load_checkpoint_results(base_checkpoint_dir, specific_checkpoint=True, stats=cleaning_stats)
grpo_results = load_checkpoint_results(grpo_checkpoint_dir, stats=cleaning_stats)

# Prepare data for human validation
output_data = []
for qid in set(base_results.keys()) & set(grpo_results.keys()):
    context = problem_id_to_context.get(qid, "")
    cot_base = base_results[qid]['reasoning_trace']
    cot_grpo = grpo_results[qid]['reasoning_trace']
    
    # Randomly decide which model goes in which position
    if random.random() < 0.5:
        output_data.append({
            "question_id": qid,
            "question_description": context,
            "cot_1": cot_base,
            "cot_2": cot_grpo,
            "type_of_cot_1": "base",
            "type_of_cot_2": "grpo"
        })
    else:
        output_data.append({
            "question_id": qid,
            "question_description": context,
            "cot_1": cot_grpo,
            "cot_2": cot_base,
            "type_of_cot_1": "grpo",
            "type_of_cot_2": "base"
        })

# Save as JSONL
with open(output_path, 'w', encoding='utf-8') as f:
    for item in output_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"Saved {len(output_data)} question pairs for human validation to {output_path}")
# Print cleaning statistics
print(cleaning_stats.report())