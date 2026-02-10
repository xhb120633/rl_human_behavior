import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

def setup_plot_style():
    """
    Set up consistent plot style across all visualizations
    """
    plt.style.use('seaborn')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['figure.dpi'] = 300

def create_custom_colormap() -> LinearSegmentedColormap:
    """
    Create a custom colormap for visualizations
    """
    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f1c40f']
    return LinearSegmentedColormap.from_list('custom', colors)

def plot_training_progression(
    data: pd.DataFrame,
    save_dir: str,
    metric: str = 'mse',
    title: str = 'Training Progression',
    ylabel: str = 'MSE',
    show_std: bool = True
) -> str:
    """
    Plot training progression with error bars
    Args:
        data: DataFrame containing training data
        save_dir: Directory to save the plot
        metric: Metric to plot
        title: Plot title
        ylabel: Y-axis label
        show_std: Whether to show standard deviation
    Returns:
        Path to saved plot file
    """
    setup_plot_style()
    
    plt.figure(figsize=(12, 8))
    
    # Plot mean values
    plt.plot(data['step'], data[f'{metric}_mean'], 'o-', label='Mean', linewidth=2)
    
    # Plot error bars if requested
    if show_std and f'{metric}_std' in data.columns:
        plt.fill_between(
            data['step'],
            data[f'{metric}_mean'] - data[f'{metric}_std'],
            data[f'{metric}_mean'] + data[f'{metric}_std'],
            alpha=0.2,
            label='Standard Deviation'
        )
    
    plt.xlabel('Training Step')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Save plot
    plot_file = os.path.join(save_dir, f'training_progression_{metric}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_file

def plot_complexity_scores(
    data: pd.DataFrame,
    save_dir: str,
    title: str = 'Complexity Scores',
    xlabel: str = 'Model',
    ylabel: str = 'Complexity Score'
) -> str:
    """
    Plot complexity scores with error bars
    Args:
        data: DataFrame containing complexity scores
        save_dir: Directory to save the plot
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
    Returns:
        Path to saved plot file
    """
    setup_plot_style()
    
    plt.figure(figsize=(12, 8))
    
    # Create bar plot
    bars = plt.bar(
        range(len(data)),
        data['mean'],
        yerr=data['std'] if 'std' in data.columns else None,
        capsize=5,
        alpha=0.7
    )
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2.,
            height + 0.01,
            f'{height:.2f}',
            ha='center',
            va='bottom'
        )
    
    plt.xticks(range(len(data)), data.index, rotation=45)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    
    # Save plot
    plot_file = os.path.join(save_dir, 'complexity_scores.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_file

def plot_similarity_matrix(
    matrix: np.ndarray,
    labels: List[str],
    save_dir: str,
    title: str = 'Similarity Matrix',
    cmap: str = 'viridis'
) -> str:
    """
    Plot similarity matrix as a heatmap
    Args:
        matrix: 2D array of similarity scores
        labels: List of labels for rows/columns
        save_dir: Directory to save the plot
        title: Plot title
        cmap: Colormap to use
    Returns:
        Path to saved plot file
    """
    setup_plot_style()
    
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        matrix,
        annot=True,
        fmt='.2f',
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        square=True
    )
    
    plt.title(title)
    
    # Save plot
    plot_file = os.path.join(save_dir, 'similarity_matrix.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_file

def plot_embedding_progression(
    embeddings: Dict[str, np.ndarray],
    save_dir: str,
    title: str = 'Embedding Progression',
    method: str = 't-SNE'
) -> str:
    """
    Plot embedding progression across different models
    Args:
        embeddings: Dictionary of embeddings for different models
        save_dir: Directory to save the plot
        title: Plot title
        method: Dimensionality reduction method used
    Returns:
        Path to saved plot file
    """
    setup_plot_style()
    
    plt.figure(figsize=(12, 8))
    
    # Create custom colormap
    cmap = create_custom_colormap()
    
    # Plot embeddings for each model
    for i, (model_name, embedding) in enumerate(embeddings.items()):
        plt.scatter(
            embedding[:, 0],
            embedding[:, 1],
            label=model_name,
            alpha=0.6,
            c=[i] * len(embedding),
            cmap=cmap
        )
    
    plt.xlabel(f'{method} Dimension 1')
    plt.ylabel(f'{method} Dimension 2')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    plot_file = os.path.join(save_dir, f'embedding_progression_{method.lower()}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_file 