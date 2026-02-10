import os
import json
import numpy as np
from typing import Dict, List, Tuple
import logging
from tqdm import tqdm
import openai
from openai import OpenAI
import tempfile
from pathlib import Path
import time
from collections import Counter
import argparse
import concurrent.futures
from threading import Lock
import itertools

# Completely disable OpenAI API logging
openai_logger = logging.getLogger("openai")
openai_logger.setLevel(logging.CRITICAL)
openai_logger.propagate = False

# Add at the top of the file, after imports
# Read API key strictly from environment for safer cluster usage
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def prepare_batch_file(thought_atoms: List[Dict], output_file: str, checkpoint_step: str) -> Tuple[str, str]:
    """
    Prepare a batch file for OpenAI Batch API to analyze thought atoms.
    
    Args:
        thought_atoms: List of thought atom dictionaries
        output_file: Path to save the batch file
        checkpoint_step: The checkpoint step these thought atoms belong to
        
    Returns:
        Tuple of (path to batch file, batch tracking file path)
    """
    # Create batch tracking file
    tracking_file = output_file.replace('.jsonl', '_tracking.json')
    
    # Prepare batch file
    with open(output_file, 'w') as f:
        for i, thought in enumerate(thought_atoms):
            question_id = thought.get('question_id', 'unknown')
            sample_id = thought.get('sample_id', 'unknown')
            custom_id = f"thought_{checkpoint_step}_{question_id}_{sample_id}_{i}"
            request = {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gpt-4.1",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"""Read the following thought atom and return a JSON list of standard psychological effects or cognitive biases that are present.
Use only the most relevant terms from established psychological concepts (e.g., "Expected Value", "Loss Aversion", "Risk Aversion", etc.).
Return only a JSON list like ["Effect1", "Effect2", ...]. No explanation or extra text.

Thought Atom:
{thought['content']}

Pattern Type: {thought['pattern_type']}"""
                        }
                    ],
                    "temperature": 0
                }
            }
            f.write(json.dumps(request) + '\n')
    
    # Write tracking information
    tracking_data = {
        "checkpoint_step": checkpoint_step,
        "batch_file": output_file,
        "num_thoughts": len(thought_atoms),
        "created_at": time.time(),
        "status": "uploaded",
        "thought_details": [
            {
                "question_id": thought.get('question_id', 'unknown'),
                "sample_id": thought.get('sample_id', 'unknown'),
                "atom_number": thought.get('atom_number', 'unknown'),
                "pattern_type": thought.get('pattern_type', 'unknown'),
                "index": i
            }
            for i, thought in enumerate(thought_atoms)
        ]
    }
    
    with open(tracking_file, 'w') as f:
        json.dump(tracking_data, f, indent=2)
    
    return output_file, tracking_file


def upload_batch_file(client: OpenAI, batch_file_path: str) -> str:
    """
    Upload a batch file to OpenAI.
    
    Args:
        client: OpenAI client instance
        batch_file_path: Path to the batch file
        
    Returns:
        File ID of the uploaded batch
    """
    with open(batch_file_path, 'rb') as f:
        file = client.files.create(
            file=f,
            purpose="batch"
        )
    return file.id

def create_batch(client: OpenAI, input_file_id: str) -> str:
    """
    Create a batch job using the uploaded file.
    
    Args:
        client: OpenAI client instance
        input_file_id: ID of the uploaded batch file
        
    Returns:
        Batch ID
    """
    batch = client.batches.create(
        input_file_id=input_file_id,
        endpoint="/v1/chat/completions",
        completion_window="24h"
    )
    return batch.id

def check_batch_status(client: OpenAI, batch_id: str) -> Dict[str, int]:
    """
    Check the status of a batch and return statistics.
    
    Args:
        client: OpenAI client instance
        batch_id: ID of the batch to check
        
    Returns:
        Dictionary with status counts
    """
    batch = client.batches.retrieve(batch_id)
    status_counts = Counter()
    status_counts[batch.status] += 1
    
    # Get request counts from BatchRequestCounts object
    total = getattr(batch.request_counts, 'total', 0)
    completed = getattr(batch.request_counts, 'completed', 0)
    failed = getattr(batch.request_counts, 'failed', 0)
    
    return {
        'status': batch.status,
        'total': total,
        'completed': completed,
        'failed': failed
    }

def download_batch_results(client: OpenAI, batch_id: str, output_file: str) -> bool:
    """
    Download batch results if available.
    
    Args:
        client: OpenAI client instance
        batch_id: ID of the batch
        output_file: Path to save the results
        
    Returns:
        True if download was successful, False otherwise
    """
    batch = client.batches.retrieve(batch_id)
    if batch.status != 'completed':
        return False
        
    if batch.output_file_id:
        content = client.files.content(batch.output_file_id)
        with open(output_file, 'w') as f:
            f.write(content.text)
        return True
    return False

def process_batch_results(results_file: str, thought_atoms: List[Dict]) -> List[Dict]:
    """
    Process downloaded batch results and combine with original thought atoms.
    
    Args:
        results_file: Path to the batch results file
        thought_atoms: Original thought atoms
        
    Returns:
        List of thought atoms with analysis results
    """
    results = []
    with open(results_file, 'r') as f:
        for line in f:
            result = json.loads(line)
            if result.get('error'):
                continue
                
            response = result['response']['body']
            content = response['choices'][0]['message']['content'].strip()
            
            # Extract indices from custom_id
            custom_id = result['custom_id']
            parts = custom_id.split('_')
            if len(parts) != 5:  # thought_step_question_sample_index
                logger.warning(f"Invalid custom_id format: {custom_id}")
                continue
                
            checkpoint_step = parts[1]
            question_id = parts[2]
            sample_id = parts[3]
            thought_idx = int(parts[4])
            
            # Get the original thought atom
            if thought_idx >= len(thought_atoms):
                logger.warning(f"Thought index {thought_idx} out of range")
                continue
                
            thought = thought_atoms[thought_idx]
            
            # Verify the thought matches the custom_id information
            if (thought.get('question_id') != question_id or 
                str(thought.get('sample_id')) != sample_id):
                logger.warning(f"Thought metadata mismatch for index {thought_idx}")
                continue
            
            try:
                analysis = json.loads(content)
                thought['psychological_analysis'] = analysis
                results.append(thought)
            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON response for thought {thought_idx}")
                continue
    
    return results

def load_thought_atoms(results_dir: str) -> Dict[str, List[Dict]]:
    """
    Load thought atoms from results directory, organized by checkpoint step.
    
    Args:
        results_dir: Directory containing evaluation results
        
    Returns:
        Dictionary mapping checkpoint steps to lists of thought atoms
    """
    logger = setup_logging()
    
    thought_atoms_by_step = {}
    
    # Load thought atoms from JSONL file
    thought_file = os.path.join(results_dir, 'thought_atoms.jsonl')
    if not os.path.exists(thought_file):
        logger.error(f"Thought atoms file not found: {thought_file}")
        return thought_atoms_by_step
    
    logger.info(f"Loading thought atoms from: {thought_file}")
    
    with open(thought_file, 'r') as f:
        for line in f:
            try:
                thought = json.loads(line)
                checkpoint_step = thought.get('model_name', '').split('_')[1] if 'checkpoint_' in thought.get('model_name', '') else 'unknown'
                
                if checkpoint_step not in thought_atoms_by_step:
                    thought_atoms_by_step[checkpoint_step] = []
                
                thought_atoms_by_step[checkpoint_step].append(thought)
            except json.JSONDecodeError as e:
                logger.warning(f"Error parsing thought atom: {e}")
                continue
    
    # Sort checkpoint steps
    sorted_steps = sorted(thought_atoms_by_step.keys(), key=lambda x: float(x) if x != 'unknown' else float('inf'))
    thought_atoms_by_step = {step: thought_atoms_by_step[step] for step in sorted_steps}
    
    logger.info(f"Loaded thought atoms for {len(thought_atoms_by_step)} checkpoint steps")
    return thought_atoms_by_step

def get_openai_client() -> OpenAI:
    """
    Initialize and return an OpenAI client with proper error handling.
    
    Returns:
        OpenAI client instance
    
    Raises:
        SystemExit: If API key is not set
    """
    logger = setup_logging()
    
    if not OPENAI_API_KEY:
        logger.error("OpenAI API key not set. Please set the OPENAI_API_KEY variable in the script.")
        raise SystemExit(1)
    
    try:
        return OpenAI(api_key=OPENAI_API_KEY)
    except Exception as e:
        logger.error(f"Failed to initialize OpenAI client: {str(e)}")
        raise SystemExit(1)

def analyze_thought_batch(client: OpenAI, thoughts: List[Dict], lock: Lock, tmp_file: str) -> List[Dict]:
    """
    Analyze a batch of thought atoms for psychological effects.
    
    Args:
        client: OpenAI client instance
        thoughts: List of thought atom dictionaries
        lock: Thread lock for file operations
        tmp_file: Path to temporary results file
        
    Returns:
        List of updated thought atoms with analysis results
    """
    results = []
    for thought in thoughts:
        try:
            response = client.chat.completions.create(
                model="gpt-4.1",
                messages=[
                    {
                        "role": "user",
                        "content": f"""Read the following thought atom and return a JSON list of standard psychological effects or cognitive biases that are present.
Use only the most relevant terms from established psychological concepts (e.g., "Expected Value", "Loss Aversion", "Risk Aversion", etc.).
Return only a JSON list like ["Effect1", "Effect2", ...]. No explanation or extra text.

Thought Atom:
{thought['content']}

Pattern Type: {thought['pattern_type']}"""
                    }
                ],
                temperature=0
            )
            
            content = response.choices[0].message.content.strip()
            
            # Remove markdown code block syntax if present
            if content.startswith('```json'):
                content = content[7:]  # Remove ```json
            if content.startswith('```'):
                content = content[3:]  # Remove ```
            if content.endswith('```'):
                content = content[:-3]  # Remove ```
            content = content.strip()
            
            # Parse the bias list from the response
            bias_list = json.loads(content)
            
            # Update the thought atom with the analysis
            thought['bias_summary'] = bias_list
            results.append(thought)
            
        except Exception as e:
            logging.error(f"Error analyzing thought {thought.get('question_id', 'unknown')}: {str(e)}")
            results.append(thought)
    
    # Save the batch results
    with lock:
        with open(tmp_file, 'a') as f:
            for result in results:
                f.write(json.dumps(result) + '\n')
    
    return results

def merge_results(thought_atoms_by_step: Dict[str, List[Dict]], tmp_file: str, results_dir: str) -> Dict[str, List[Dict]]:
    """
    Merge temporary results back into the original data structure.
    
    Args:
        thought_atoms_by_step: Original data structure
        tmp_file: Path to temporary results file
        results_dir: Directory to save final results
        
    Returns:
        Updated data structure with merged results
    """
    # Load all results from temporary file
    processed_results = {}
    with open(tmp_file, 'r') as f:
        for line in f:
            result = json.loads(line)
            key = (result['question_id'], result['model_name'], result['sample_id'])
            processed_results[key] = result
    
    # Update original data structure
    for step, thoughts in thought_atoms_by_step.items():
        for i, thought in enumerate(thoughts):
            key = (thought['question_id'], thought['model_name'], thought['sample_id'])
            if key in processed_results:
                thoughts[i] = processed_results[key]
    
    # Save final results
    final_file = os.path.join(results_dir, 'thought_atoms.jsonl')
    with open(final_file, 'w') as f:
        for step, thoughts in thought_atoms_by_step.items():
            for thought in thoughts:
                f.write(json.dumps(thought) + '\n')
    
    return thought_atoms_by_step

def process_results_files(results_dir: str, max_workers: int = 10) -> None:
    """
    Process thought atoms and analyze them for psychological effects using multi-threading.
    
    Args:
        results_dir: Directory containing evaluation results
        max_workers: Maximum number of concurrent API calls
    """
    logger = setup_logging()
    client = get_openai_client()
    
    # Extract dataset name from results_dir
    dataset_name = os.path.basename(os.path.normpath(results_dir))
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join("./results", "thought_analysis", dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output will be saved to: {output_dir}")
    
    # Create temporary file for batch results
    tmp_file = os.path.join(output_dir, f"temp_results_{dataset_name}.jsonl")
    if os.path.exists(tmp_file):
        os.remove(tmp_file)  # Clear previous results
    
    # Load thought atoms
    thought_atoms_by_step = load_thought_atoms(results_dir)
    if not thought_atoms_by_step:
        logger.error(f"No thought atoms found in {results_dir}")
        return
    
    # Initialize counters and statistics
    total_processed = 0
    total_updated = 0
    total_errors = 0
    bias_term_counter = Counter()
    batch_statistics = []
    
    # Create a lock for file operations
    file_lock = Lock()
    
    # Process each checkpoint step
    for step, thoughts in thought_atoms_by_step.items():
        logger.info(f"\nProcessing checkpoint step {step} with {len(thoughts)} thoughts")
        
        # Initialize batch counters
        batch_processed = 0
        batch_updated = 0
        batch_bias_counter = Counter()
        batch_total_terms = 0
        
        # Filter out already processed thoughts
        unprocessed_thoughts = [t for t in thoughts if 'bias_summary' not in t]
        if not unprocessed_thoughts:
            logger.info(f"No unprocessed thoughts in step {step}")
            continue
        
        # Split thoughts into batches
        batch_size = max_workers
        thought_batches = [unprocessed_thoughts[i:i + batch_size] 
                         for i in range(0, len(unprocessed_thoughts), batch_size)]
        
        # Process batches in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for batch in thought_batches:
                futures.append(executor.submit(analyze_thought_batch, client, batch, file_lock, tmp_file))
            
            # Process results as they complete
            for future in tqdm(concurrent.futures.as_completed(futures), 
                             total=len(futures), 
                             desc=f"Processing step {step}"):
                try:
                    results = future.result()
                    batch_processed += len(results)
                    
                    for result in results:
                        if 'bias_summary' in result:
                            batch_updated += 1
                            batch_bias_counter.update(result['bias_summary'])
                            batch_total_terms += len(result['bias_summary'])
                            bias_term_counter.update(result['bias_summary'])
                    
                except Exception as e:
                    logger.error(f"Error processing batch: {str(e)}")
                    total_errors += 1
        
        # Update total counters
        total_processed += batch_processed
        total_updated += batch_updated
        
        # Store batch statistics
        batch_stats = {
            "step": step,
            "processed": batch_processed,
            "updated": batch_updated,
            "total_terms": batch_total_terms,
            "unique_terms": len(batch_bias_counter),
            "top_terms": dict(batch_bias_counter.most_common(5))
        }
        batch_statistics.append(batch_stats)
        
        # Log batch summary
        logger.info(f"\nStep {step} Summary:")
        logger.info(f"Processed items: {batch_processed}")
        logger.info(f"Updated items: {batch_updated}")
        logger.info(f"Total bias terms found: {batch_total_terms}")
        logger.info(f"Unique bias terms: {len(batch_bias_counter)}")
        logger.info("Top 5 bias terms in this step:")
        for term, count in batch_bias_counter.most_common(5):
            logger.info(f"- {term}: {count}")
    
    # Only attempt to merge results if we have processed any thoughts
    if total_processed > 0:
        # Merge results back into original data structure
        logger.info("\nMerging results back into original data structure...")
        try:
            thought_atoms_by_step = merge_results(thought_atoms_by_step, tmp_file, results_dir)
        except FileNotFoundError:
            logger.error("No results to merge - no thoughts were processed successfully")
            return
    else:
        logger.warning("No thoughts were processed - skipping merge step")
        return
    
    # Print bias term summary
    logger.info("\nOverall Bias Term Summary:")
    logger.info(f"Total unique bias terms: {len(bias_term_counter)}")
    logger.info(f"Total bias term occurrences: {sum(bias_term_counter.values())}")
    logger.info("\nTop 20 most frequent bias terms:")
    for term, count in bias_term_counter.most_common(20):
        logger.info(f"- {term}: {count}")
    
    # Save detailed summary to a file
    summary_file = os.path.join(output_dir, f"bias_term_summary_{dataset_name}.json")
    with open(summary_file, 'w') as f:
        json.dump({
            "total_unique_terms": len(bias_term_counter),
            "total_occurrences": sum(bias_term_counter.values()),
            "term_counts": dict(bias_term_counter.most_common()),
            "batch_statistics": batch_statistics
        }, f, indent=2)
    logger.info(f"\nDetailed bias term summary saved to: {summary_file}")
    
    # Clean up temporary file
    if os.path.exists(tmp_file):
        os.remove(tmp_file)
    
    # Final summary
    logger.info("\nProcessing Summary:")
    logger.info(f"Total thought atoms processed: {total_processed}")
    logger.info(f"Total thought atoms updated: {total_updated}")
    logger.info(f"Total errors encountered: {total_errors}")
    logger.info("Processing completed")

def main():
    parser = argparse.ArgumentParser(description='Process thought atoms for psychological effects')
    parser.add_argument('--results_dir', default='./results/eval_results/GRPO',
                      help='Directory containing evaluation results')
    parser.add_argument('--max_workers', type=int, default=10,
                      help='Maximum number of concurrent API calls')
    args = parser.parse_args()
    
    # Get the absolute path of the results directory
    results_dir = os.path.abspath(args.results_dir)
    logger = setup_logging()
    
    # Check if the directory exists
    if not os.path.exists(results_dir):
        logger.error(f"Results directory does not exist: {results_dir}")
        logger.info(f"Current working directory: {os.getcwd()}")
        logger.info(f"Please ensure the directory exists and try again")
        return
    
    logger.info(f"Processing results from: {results_dir}")
    process_results_files(results_dir, args.max_workers)

if __name__ == "__main__":
    main() 