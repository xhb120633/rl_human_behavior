import os
import pandas as pd
import json
from datetime import datetime
from pathlib import Path
import re
from typing import Dict, List, Optional
import logging
from tqdm import tqdm

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def extract_step_number(filename: str) -> Optional[int]:
    """Extract step number from filename."""
    match = re.search(r'checkpoint-(\d+)-test', filename)
    if match:
        return int(match.group(1))
    return None

def calculate_reward(model_brate: float, human_brate: float) -> float:
    """Calculate prediction reward."""
    return 1 - (model_brate - human_brate) ** 2

def process_csv_file(file_path: str, checkpoint_step: int) -> List[Dict]:
    """Process a single CSV file and convert to our format."""
    # Read CSV file
    df = pd.read_csv(file_path)
    
    # Convert to list of dictionaries in our format
    results = []
    
    # Group by problem_id to collect all related data
    for problem_id in df['problem_id'].unique():
        problem_data = df[df['problem_id'] == problem_id].iloc[0]
        
        # Create result dictionary
        result = {
            'question_id': str(problem_id),  # Convert to string to match existing format
            'prompt': problem_data['prompts'],  # Assuming this is the prompt column
            'samples': [{
                'completion': problem_data['completions'],
                'model_name': f'checkpoint_{checkpoint_step}',
                'response': problem_data['completions'],  # Using completion as response
                'reward': calculate_reward(problem_data['model_bRate'], problem_data['human_bRate']),
                'metadata': {
                    'model_brate': problem_data['model_bRate'],
                    'human_brate': problem_data['human_bRate'],
                    'step': checkpoint_step
                }
            }]
        }
        results.append(result)
    
    return results

def process_all_files():
    """Process all test CSV files and save in our format."""
    logger = setup_logging()
    
    # Set fixed input and output directories
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.abspath(os.path.join(script_dir, 'results/Gemma-2B-GRPO'))
    output_dir = os.path.abspath(os.path.join(script_dir, 'results/eval_results/Gemma-2B-GRPO'))
    
    # Create output directory structure
    os.makedirs(output_dir, exist_ok=True)
    
    # Get current timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # First, process base model (step 0)
    base_model_file = os.path.join(input_dir, 'base-test.csv')
    if os.path.exists(base_model_file):
        logger.info("Processing base model first...")
        try:
            # Create base model directory
            base_dir = os.path.join(output_dir, 'base', timestamp)
            os.makedirs(base_dir, exist_ok=True)
            
            # Process base model file
            results = process_csv_file(base_model_file, 0)
            
            # Save results
            output_file = os.path.join(base_dir, 'detailed_results.jsonl')
            with open(output_file, 'w') as f:
                for result in results:
                    f.write(json.dumps(result) + '\n')
            
            logger.info(f"Processed base model and saved to {output_file}")
        except Exception as e:
            logger.error(f"Error processing base model: {str(e)}")
    
    # Find all checkpoint test CSV files
    csv_files = []
    for file in os.listdir(input_dir):
        if file.endswith('-test.csv') and 'checkpoint' in file:
            step = extract_step_number(file)
            if step is not None:
                csv_files.append((file, step))
    
    if not csv_files:
        logger.error(f"No checkpoint test CSV files found in {input_dir}")
        return
    
    # Sort by numeric step number
    csv_files.sort(key=lambda x: x[1])
    logger.info(f"Found {len(csv_files)} checkpoint files to process in order: {[f[0] for f in csv_files]}")
    
    # Process each checkpoint file
    for file, step in tqdm(csv_files, desc="Processing checkpoint files"):
        try:
            # Create checkpoint directory with consistent naming
            checkpoint_dir = os.path.join(output_dir, f'checkpoint_{step}', timestamp)
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            # Process file
            results = process_csv_file(os.path.join(input_dir, file), step)
            
            # Save results
            output_file = os.path.join(checkpoint_dir, 'detailed_results.jsonl')
            with open(output_file, 'w') as f:
                for result in results:
                    f.write(json.dumps(result) + '\n')
            
            logger.info(f"Processed {file} and saved to {output_file}")
            
        except Exception as e:
            logger.error(f"Error processing {file}: {str(e)}")
            continue
    
    logger.info("Finished processing all files")

if __name__ == "__main__":
    process_all_files() 