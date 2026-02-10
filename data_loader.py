import os
import json
import pandas as pd
import re
from typing import Dict, List, Any, Optional
from tqdm import tqdm
from collections import defaultdict

def extract_step_from_name(model_name: str) -> int:
    """
    Extract step number from model name
    Returns 0 for base model, step number for checkpoints
    """
    if model_name == 'base':
        return 0
    
    # Extract step number from checkpoint name (e.g., 'checkpoint_1000' -> 1000)
    match = re.search(r'checkpoint_(\d+)', model_name)
    if match:
        return int(match.group(1))
    return 0

def load_results(results_dir: str, base_model_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Load results from evaluation directory
    Args:
        results_dir: Directory containing evaluation results
        base_model_name: Optional name of base model directory
    Returns:
        Dictionary containing loaded data and statistics
    """
    print(f"\nLooking for results in: {os.path.abspath(results_dir)}")
    
    all_data = []
    stats = defaultdict(lambda: {'total_samples': 0})
    
    # Process base model if provided
    if base_model_name:
        print(f"\nProcessing base model: {base_model_name}")
        base_model_dir = os.path.join(results_dir, base_model_name)
        if os.path.isdir(base_model_dir):
            print(f"Found base model directory: {base_model_dir}")
            
            for timestamp in os.listdir(base_model_dir):
                # Try both possible result file names
                for results_file_name in ["detailed_results.jsonl", "detailed_results_with_metrics.jsonl"]:
                    results_file = os.path.join(base_model_dir, timestamp, results_file_name)
                    if os.path.exists(results_file):
                        print(f"Processing {results_file}")
                        
                        with open(results_file, 'r') as f:
                            for line in tqdm(f, desc="Processing base model samples"):
                                result = json.loads(line)
                                question_id = result['question_id']
                                
                                for i, sample in enumerate(result['samples']):
                                    # Check for either 'completion' or 'response' field
                                    completion = sample.get('completion') or sample.get('response')
                                    if not completion:
                                        print(f"Warning: No completion/response found in sample {i}")
                                        continue
                                    
                                    all_data.append({
                                        'question_id': question_id,
                                        'model_name': 'base',
                                        'step': 0,
                                        'sample_id': i,
                                        'completion': completion,
                                        'metadata': sample.get('metadata', {})
                                    })
                                    stats['base']['total_samples'] += 1
                        break
    
    # Process checkpoint results
    print("\nProcessing checkpoint results...")
    checkpoint_dirs = [d for d in os.listdir(results_dir) if d.startswith("checkpoint_")]
    for item in tqdm(checkpoint_dirs, desc="Processing checkpoints"):
        if item.startswith("checkpoint_"):
            checkpoint_dir = os.path.join(results_dir, item)
            if os.path.isdir(checkpoint_dir):
                try:
                    step = int(item.split("_")[1])
                    model_name = f"checkpoint_{step}"
                    print(f"\nProcessing {model_name}")
                    
                    for timestamp in os.listdir(checkpoint_dir):
                        # Try both possible result file names
                        for results_file_name in ["detailed_results.jsonl", "detailed_results_with_metrics.jsonl"]:
                            results_file = os.path.join(checkpoint_dir, timestamp, results_file_name)
                            if os.path.exists(results_file):
                                print(f"Processing {results_file}")
                                
                                with open(results_file, 'r') as f:
                                    for line in tqdm(f, desc=f"Processing {model_name} samples"):
                                        result = json.loads(line)
                                        question_id = result['question_id']
                                        
                                        for i, sample in enumerate(result['samples']):
                                            # Check for either 'completion' or 'response' field
                                            completion = sample.get('completion') or sample.get('response')
                                            if not completion:
                                                print(f"Warning: No completion/response found in sample {i}")
                                                continue
                                            
                                            all_data.append({
                                                'question_id': question_id,
                                                'model_name': model_name,
                                                'step': step,
                                                'sample_id': i,
                                                'completion': completion,
                                                'metadata': sample.get('metadata', {})
                                            })
                                            stats[model_name]['total_samples'] += 1
                                break
                except (ValueError, IndexError) as e:
                    print(f"Could not extract step number from {item}: {e}")
                    continue
    
    # Convert to DataFrame
    df = pd.DataFrame(all_data)
    
    # Print stats
    print("\nProcessing Summary:")
    for model_name, model_stats in stats.items():
        print(f"Model: {model_name}")
        print(f"  Total samples: {model_stats['total_samples']}")
    
    return {
        'data': df,
        'stats': dict(stats)
    }

def load_embeddings(save_dir: str) -> pd.DataFrame:
    """
    Load embeddings from save directory
    Args:
        save_dir: Directory containing saved embeddings
    Returns:
        DataFrame containing embeddings
    """
    embeddings_file = os.path.join(save_dir, 'embeddings.jsonl')
    if not os.path.exists(embeddings_file):
        raise FileNotFoundError(f"No embeddings file found at {embeddings_file}")
    
    embeddings = []
    with open(embeddings_file, 'r') as f:
        for line in f:
            embeddings.append(json.loads(line))
    
    return pd.DataFrame(embeddings)

def load_cluster_results(save_dir: str) -> pd.DataFrame:
    """
    Load cluster results from save directory
    Args:
        save_dir: Directory containing cluster results
    Returns:
        DataFrame containing cluster assignments
    """
    cluster_file = os.path.join(save_dir, 'cluster_results.jsonl')
    if not os.path.exists(cluster_file):
        raise FileNotFoundError(f"No cluster results file found at {cluster_file}")
    
    clusters = []
    with open(cluster_file, 'r') as f:
        for line in f:
            clusters.append(json.loads(line))
    
    return pd.DataFrame(clusters) 