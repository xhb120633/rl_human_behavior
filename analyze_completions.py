import os
import json
import logging
from transformers import AutoTokenizer
from collections import defaultdict
from tqdm import tqdm

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_checkpoint_results(results_dir: str) -> dict:
    """Load all checkpoint results organized by step and question_id."""
    logger = logging.getLogger(__name__)
    checkpoint_results = defaultdict(lambda: defaultdict(list))
    
    # Find all checkpoint directories
    for step_dir in os.listdir(results_dir):
        if not step_dir.startswith('checkpoint_'):
            continue
            
        step = step_dir.split('_')[1]
        step_path = os.path.join(results_dir, step_dir)
        
        if not os.path.isdir(step_path):
            continue
            
        # Look for timestamp folders within the checkpoint directory
        for timestamp_dir in os.listdir(step_path):
            timestamp_path = os.path.join(step_path, timestamp_dir)
            if not os.path.isdir(timestamp_path):
                continue
                
            results_file = os.path.join(timestamp_path, 'detailed_results.jsonl')
            if not os.path.exists(results_file):
                continue
                
            logger.info(f"Loading results from: {results_file}")
            
            with open(results_file, 'r') as f:
                for line in f:
                    try:
                        result = json.loads(line.strip())
                        question_id = result['question_id']
                        checkpoint_results[step][question_id].append(result)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Error parsing result: {e}")
                        continue
    
    return checkpoint_results

def load_thought_atoms(thought_atoms_path: str) -> dict:
    """Load all thought atoms from the JSONL file."""
    thought_atoms = defaultdict(lambda: defaultdict(list))
    try:
        with open(thought_atoms_path, 'r') as f:
            for line in f:
                try:
                    atom = json.loads(line.strip())
                    question_id = atom.get('question_id')
                    model_name = atom.get('model_name')
                    if question_id and model_name:
                        step = model_name.split('_')[1]  # Extract step from model_name
                        thought_atoms[step][question_id].append(atom)
                except json.JSONDecodeError as e:
                    logging.warning(f"Error parsing thought atom: {e}")
    except FileNotFoundError:
        logging.error(f"Thought atoms file not found: {thought_atoms_path}")
    return thought_atoms

def analyze_completions():
    logger = setup_logging()
    
    # Initialize tokenizer
    logger.info("Initializing Qwen tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    
    # Paths
    results_dir = "./results/eval_results/GRPO"
    thought_atoms_path = os.path.join(results_dir, "thought_atoms.jsonl")
    summary_path = "./results/thought_analysis/GRPO/scoring_summary_GRPO.jsonl"
    
    # Load thought atoms
    logger.info("Loading thought atoms...")
    thought_atoms = load_thought_atoms(thought_atoms_path)
    logger.info(f"Loaded thought atoms for {len(thought_atoms)} steps")
    
    # Load checkpoint results
    logger.info("Loading checkpoint results...")
    checkpoint_results = load_checkpoint_results(results_dir)
    logger.info(f"Loaded checkpoint results for {len(checkpoint_results)} steps")
    
    # Load summary file
    logger.info("Loading summary file...")
    results = []
    with open(summary_path, 'r') as f:
        for line in f:
            try:
                result = json.loads(line.strip())
                results.append(result)
            except json.JSONDecodeError as e:
                logging.error(f"Error parsing line: {e}")
    
    # Process each result
    logger.info("Processing completions...")
    for result in tqdm(results, desc="Analyzing completions"):
        question_id = result["question_id"]
        step = result["checkpoint_step"]
        
        # Get completion from checkpoint results
        if step not in checkpoint_results or question_id not in checkpoint_results[step]:
            logger.warning(f"No completion found for step {step}, question {question_id}")
            continue
            
        # Get the first completion for this question and step
        checkpoint_result = checkpoint_results[step][question_id][0]
        
        # Check if samples exist and have completions
        if 'samples' not in checkpoint_result or not checkpoint_result['samples']:
            logger.warning(f"No samples found for step {step}, question {question_id}")
            continue
            
        # Get the first sample's completion
        sample = checkpoint_result['samples'][0]
        if 'completion' not in sample:
            logger.warning(f"No completion found in sample for step {step}, question {question_id}")
            continue
            
        completion = sample['completion']
        
        if not completion:
            logger.warning(f"Empty completion for step {step}, question {question_id}")
            continue
        
        # Count tokens in completion
        token_count = len(tokenizer.encode(completion))
        
        # Count thought atoms for this question and step
        thought_atom_count = len(thought_atoms.get(step, {}).get(question_id, []))
        
        # Add counts to the result
        result["num_tokens"] = token_count
        result["num_thought_atoms"] = thought_atom_count
    
    # Save updated summary
    output_path = "./results/thought_analysis/GRPO/scoring_summary_GRPO_with_counts.jsonl"
    with open(output_path, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    logger.info(f"Analysis complete. Updated summary saved to: {output_path}")

if __name__ == "__main__":
    analyze_completions() 