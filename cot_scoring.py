import os
import json
import logging
from tqdm import tqdm
import openai
from openai import OpenAI
import time
from collections import Counter
import argparse
import concurrent.futures
from threading import Lock
from typing import Dict, List, Tuple
import re

# Disable OpenAI API logging
openai_logger = logging.getLogger("openai")
openai_logger.setLevel(logging.CRITICAL)
openai_logger.propagate = False

# API key setup
OPENAI_API_KEY = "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"  # Replace with your actual API key

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def extract_question_context(prompt: str) -> str:
    """
    Extract the question context from the prompt using regex.
    
    Args:
        prompt: The full prompt string
        
    Returns:
        The extracted question context
    """
    # Pattern to match the question context between the last instruction and the assistant tag
    pattern = r'Option A offers.*?<\|im_end\|>'
    match = re.search(pattern, prompt, re.DOTALL)
    if match:
        return match.group(0).replace('<|im_end|>', '').strip()
    return "No question context found"

def load_detailed_results(results_dir: str) -> Dict[str, List[Dict]]:
    """
    Load detailed results from results directory, organized by checkpoint step.
    
    Args:
        results_dir: Directory containing evaluation results
        
    Returns:
        Dictionary mapping checkpoint steps to lists of results
    """
    logger = setup_logging()
    
    results_by_step = {}
    
    # Load detailed results from JSONL files in each step directory
    for step_dir in os.listdir(results_dir):
        if not step_dir.startswith('checkpoint_'):
            continue
            
        step = step_dir.split('_')[1]
        step_path = os.path.join(results_dir, step_dir)
        
        if not os.path.isdir(step_path):
            continue
            
        # Look for timestamp folders within the checkpoint directory
        timestamp_found = False
        for timestamp_dir in os.listdir(step_path):
            timestamp_path = os.path.join(step_path, timestamp_dir)
            if not os.path.isdir(timestamp_path):
                continue
                
            results_file = os.path.join(timestamp_path, 'detailed_results.jsonl')
            if not os.path.exists(results_file):
                continue
                
            logger.info(f"Loading detailed results from: {results_file}")
            
            with open(results_file, 'r') as f:
                for line in f:
                    try:
                        result = json.loads(line)
                        if step not in results_by_step:
                            results_by_step[step] = []
                        results_by_step[step].append(result)
                        timestamp_found = True
                    except json.JSONDecodeError as e:
                        logger.warning(f"Error parsing result: {e}")
                        continue
        
        if not timestamp_found:
            logger.warning(f"No detailed results found for step {step} in {step_path}")
    
    # Sort checkpoint steps
    sorted_steps = sorted(results_by_step.keys(), key=lambda x: float(x) if x != 'unknown' else float('inf'))
    results_by_step = {step: results_by_step[step] for step in sorted_steps}
    
    logger.info(f"Loaded results for {len(results_by_step)} checkpoint steps")
    return results_by_step

def get_openai_client() -> OpenAI:
    """
    Initialize and return an OpenAI client with proper error handling.
    
    Returns:
        OpenAI client instance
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

def analyze_completion_batch(client: OpenAI, results: List[Dict], lock: Lock, tmp_file: str, test_mode: bool = False) -> List[Dict]:
    """
    Analyze a batch of completions for quality.
    
    Args:
        client: OpenAI client instance
        results: List of result dictionaries
        lock: Thread lock for file operations
        tmp_file: Path to temporary results file
        test_mode: If True, only process the first example and show detailed information
        
    Returns:
        List of updated results with analysis
    """
    processed_results = []
    for result in results:
        try:
            # Extract question context from prompt
            question_context = extract_question_context(result['prompt'])
            
            # Process each sample
            for sample in result['samples']:
                if test_mode:
                    print("\n=== Test Mode: Processing First Example ===")
                    print("\nQuestion Context:")
                    print(question_context)
                    print("\nCompletion:")
                    print(sample['completion'])
                    print("\nSending to GPT-4 with prompt:")
                
                response = client.chat.completions.create(
                    model="gpt-4.1",
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert in judgment and decision-making."
                        },
                        {
                            "role": "user",
                            "content": f"""As an expert in judgment and decision-making, please evaluate the reasoning and prediction of the following question. Provide a single integer score from 0 to 100 based on the quality of the completion.

Question:
{question_context}

Completion:
{sample['completion']}

Return only a JSON object with a single score:
{{
    "overall_score": <score>
}}"""
                        }
                    ],
                    temperature=0
                )
                
                if test_mode:
                    print("\nGPT-4 Response:")
                    print(response.choices[0].message.content)
                
                content = response.choices[0].message.content.strip()
                
                # Remove markdown code block syntax if present
                if content.startswith('```json'):
                    content = content[7:]
                if content.startswith('```'):
                    content = content[3:]
                if content.endswith('```'):
                    content = content[:-3]
                content = content.strip()
                
                # Parse the scoring results
                scoring_results = json.loads(content)
                
                if test_mode:
                    print("\nParsed Scoring Results:")
                    print(json.dumps(scoring_results, indent=2))
                    print("\n=== Test Mode Complete ===")
                    return processed_results
                
                # Update the sample with the scoring results
                if 'metadata' not in sample:
                    sample['metadata'] = {}
                sample['metadata']['llm_scoring'] = scoring_results
                
                # Save to summary file
                with lock:
                    with open(tmp_file, 'a') as f:
                        summary = {
                            'question_id': result['question_id'],
                            'checkpoint_step': sample['model_name'].split('_')[1],
                            'sample_id': sample.get('sample_id', 0),
                            'llm_scoring': scoring_results
                        }
                        f.write(json.dumps(summary) + '\n')
            
            processed_results.append(result)
            
        except Exception as e:
            logging.error(f"Error analyzing result {result.get('question_id', 'unknown')}: {str(e)}")
            processed_results.append(result)
    
    return processed_results

def merge_results(results_by_step: Dict[str, List[Dict]], results_dir: str) -> None:
    """
    Merge results back into the original data structure and save.
    
    Args:
        results_by_step: Dictionary of results by checkpoint step
        results_dir: Directory to save final results
    """
    # Save final results
    final_file = os.path.join(results_dir, 'detailed_results.jsonl')
    with open(final_file, 'w') as f:
        for step, results in results_by_step.items():
            for result in results:
                f.write(json.dumps(result) + '\n')

def process_results_files(results_dir: str, max_workers: int = 10, test_mode: bool = False) -> None:
    """
    Process detailed results and analyze them using multi-threading.
    
    Args:
        results_dir: Directory containing evaluation results
        max_workers: Maximum number of concurrent API calls
        test_mode: If True, only process the first example and show detailed information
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
    tmp_file = os.path.join(output_dir, f"scoring_summary_{dataset_name}.jsonl")
    if os.path.exists(tmp_file):
        os.remove(tmp_file)  # Clear previous results
    
    # Load detailed results
    results_by_step = load_detailed_results(results_dir)
    if not results_by_step:
        logger.error(f"No results found in {results_dir}")
        return
    
    if test_mode:
        logger.info("Running in test mode - processing first example only")
        # Get the first result from the first step
        first_step = next(iter(results_by_step))
        first_result = results_by_step[first_step][0]
        analyze_completion_batch(client, [first_result], Lock(), tmp_file, test_mode=True)
        return
    
    # Initialize counters and statistics
    total_processed = 0
    total_updated = 0
    total_errors = 0
    score_statistics = []
    
    # Create a lock for file operations
    file_lock = Lock()
    
    # Process each checkpoint step
    for step, results in results_by_step.items():
        logger.info(f"\nProcessing checkpoint step {step} with {len(results)} results")
        
        # Initialize batch counters
        batch_processed = 0
        batch_updated = 0
        batch_scores = []
        
        # Filter out already processed results
        unprocessed_results = [r for r in results if not any('llm_scoring' in s.get('metadata', {}) for s in r['samples'])]
        if not unprocessed_results:
            logger.info(f"No unprocessed results in step {step}")
            continue
        
        # Split results into batches
        batch_size = max_workers
        result_batches = [unprocessed_results[i:i + batch_size] 
                         for i in range(0, len(unprocessed_results), batch_size)]
        
        # Process batches in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for batch in result_batches:
                futures.append(executor.submit(analyze_completion_batch, client, batch, file_lock, tmp_file))
            
            # Process results as they complete
            for future in tqdm(concurrent.futures.as_completed(futures), 
                             total=len(futures), 
                             desc=f"Processing step {step}"):
                try:
                    processed_results = future.result()
                    batch_processed += len(processed_results)
                    
                    for result in processed_results:
                        for sample in result['samples']:
                            if 'llm_scoring' in sample.get('metadata', {}):
                                batch_updated += 1
                                batch_scores.append(sample['metadata']['llm_scoring']['overall_score'])
                    
                except Exception as e:
                    logger.error(f"Error processing batch: {str(e)}")
                    total_errors += 1
        
        # Update total counters
        total_processed += batch_processed
        total_updated += batch_updated
        
        # Calculate batch statistics
        if batch_scores:
            batch_stats = {
                "step": step,
                "processed": batch_processed,
                "updated": batch_updated,
                "mean_score": sum(batch_scores) / len(batch_scores),
                "min_score": min(batch_scores),
                "max_score": max(batch_scores),
                "score_distribution": {
                    "0-20": len([s for s in batch_scores if s <= 20]),
                    "21-40": len([s for s in batch_scores if 21 <= s <= 40]),
                    "41-60": len([s for s in batch_scores if 41 <= s <= 60]),
                    "61-80": len([s for s in batch_scores if 61 <= s <= 80]),
                    "81-100": len([s for s in batch_scores if s >= 81])
                }
            }
            score_statistics.append(batch_stats)
        
        # Log batch summary
        logger.info(f"\nStep {step} Summary:")
        logger.info(f"Processed results: {batch_processed}")
        logger.info(f"Updated results: {batch_updated}")
        if batch_scores:
            logger.info(f"Mean score: {sum(batch_scores) / len(batch_scores):.2f}")
            logger.info(f"Score range: {min(batch_scores)} - {max(batch_scores)}")
    
    # Only attempt to merge results if we have processed any results
    if total_processed > 0:
        # Merge results back into original data structure
        logger.info("\nMerging results back into original data structure...")
        try:
            merge_results(results_by_step, results_dir)
        except FileNotFoundError:
            logger.error("No results to merge - no results were processed successfully")
            return
    else:
        logger.warning("No results were processed - skipping merge step")
        return
    
    # Save detailed summary to a file
    summary_file = os.path.join(output_dir, f"scoring_summary_{dataset_name}.json")
    with open(summary_file, 'w') as f:
        json.dump({
            "total_processed": total_processed,
            "total_updated": total_updated,
            "total_errors": total_errors,
            "score_statistics": score_statistics
        }, f, indent=2)
    logger.info(f"\nDetailed scoring summary saved to: {summary_file}")
    
    # Final summary
    logger.info("\nProcessing Summary:")
    logger.info(f"Total results processed: {total_processed}")
    logger.info(f"Total results updated: {total_updated}")
    logger.info(f"Total errors encountered: {total_errors}")
    logger.info("Processing completed")

def main():
    parser = argparse.ArgumentParser(description='Score completions using GPT-4 as a judgment expert')
    parser.add_argument('--results_dir', default='./results/eval_results/GRPO',
                      help='Directory containing evaluation results')
    parser.add_argument('--max_workers', type=int, default=10,
                      help='Maximum number of concurrent API calls')
    parser.add_argument('--test_mode', action='store_true',
                      help='Run in test mode - process only the first example and show detailed information')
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
    process_results_files(results_dir, args.max_workers, args.test_mode)

if __name__ == "__main__":
    main() 