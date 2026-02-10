import os
import json
import logging
import random
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Union, Tuple
from pathlib import Path
from datetime import datetime
import re

def setup_logging(
    log_dir: str,
    name: str = 'rl_reasoning',
    level: int = logging.INFO
) -> logging.Logger:
    """
    Set up logging configuration
    Args:
        log_dir: Directory to save log files
        name: Logger name
        level: Logging level
    Returns:
        Configured logger
    """
    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_formatter = logging.Formatter(
        '%(levelname)s - %(message)s'
    )
    
    # Create file handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    return logger

def set_random_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def save_json(
    data: Union[Dict, List],
    file_path: str,
    indent: int = 2
) -> None:
    """
    Save data to JSON file
    Args:
        data: Data to save
        file_path: Path to save file
        indent: JSON indentation level
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

def load_json(file_path: str) -> Union[Dict, List]:
    """
    Load data from JSON file
    Args:
        file_path: Path to JSON file
    Returns:
        Loaded data
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_step_from_name(model_name: str) -> int:
    """
    Extract step number from model name
    Args:
        model_name: Model name string
    Returns:
        Step number (0 for base model)
    """
    if model_name == 'base':
        return 0
    match = re.search(r'checkpoint_(\d+)', model_name)
    return int(match.group(1)) if match else 0

def get_checkpoint_dirs(
    results_dir: str,
    base_model_name: Optional[str] = None
) -> List[str]:
    """
    Get list of checkpoint directories
    Args:
        results_dir: Results directory
        base_model_name: Optional base model name
    Returns:
        List of checkpoint directories
    """
    dirs = []
    if base_model_name:
        base_dir = os.path.join(results_dir, base_model_name)
        if os.path.isdir(base_dir):
            dirs.append(base_dir)
    
    for item in os.listdir(results_dir):
        if item.startswith('checkpoint_'):
            dirs.append(os.path.join(results_dir, item))
    
    return sorted(dirs, key=extract_step_from_name)

def create_save_dir(base_dir: str, prefix: str = '') -> str:
    """
    Create a new save directory with timestamp
    Args:
        base_dir: Base directory
        prefix: Optional prefix for directory name
    Returns:
        Path to created directory
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join(base_dir, f'{prefix}{timestamp}')
    os.makedirs(save_dir, exist_ok=True)
    return save_dir

def format_float(value: float, precision: int = 4) -> str:
    """
    Format float value with specified precision
    Args:
        value: Float value to format
        precision: Number of decimal places
    Returns:
        Formatted string
    """
    return f'{value:.{precision}f}'

def batch_iterator(
    items: List[Any],
    batch_size: int
) -> List[Any]:
    """
    Iterate over items in batches
    Args:
        items: List of items
        batch_size: Size of each batch
    Yields:
        Batch of items
    """
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

def normalize_scores(
    scores: np.ndarray,
    method: str = 'minmax'
) -> np.ndarray:
    """
    Normalize scores using specified method
    Args:
        scores: Array of scores
        method: Normalization method ('minmax' or 'zscore')
    Returns:
        Normalized scores
    """
    if method == 'minmax':
        min_val = np.min(scores)
        max_val = np.max(scores)
        if max_val == min_val:
            return np.zeros_like(scores)
        return (scores - min_val) / (max_val - min_val)
    elif method == 'zscore':
        mean = np.mean(scores)
        std = np.std(scores)
        if std == 0:
            return np.zeros_like(scores)
        return (scores - mean) / std
    else:
        raise ValueError(f"Unknown normalization method: {method}")

def merge_dictionaries(
    dicts: List[Dict[str, Any]],
    merge_lists: bool = True
) -> Dict[str, Any]:
    """
    Merge multiple dictionaries
    Args:
        dicts: List of dictionaries to merge
        merge_lists: Whether to merge lists instead of overwriting
    Returns:
        Merged dictionary
    """
    result = {}
    for d in dicts:
        for k, v in d.items():
            if k in result and merge_lists and isinstance(v, list):
                result[k].extend(v)
            else:
                result[k] = v
    return result

def get_file_size(file_path: str) -> Tuple[float, str]:
    """
    Get file size in human-readable format
    Args:
        file_path: Path to file
    Returns:
        Tuple of (size, unit)
    """
    size = os.path.getsize(file_path)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return size, unit
        size /= 1024
    return size, 'TB' 