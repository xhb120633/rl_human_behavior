import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Optional, Dict, Any, List, Tuple
from collections import defaultdict

def calculate_mse_stats(rewards: List[float]) -> Tuple[float, float]:
    """
    Calculate MSE (1 - reward) mean and standard error.
    
    Args:
        rewards: List of reward values
        
    Returns:
        Tuple of (mean_mse, standard_error)
    """
    mse_values = [1 - r for r in rewards]
    mean_mse = np.mean(mse_values)
    se_mse = np.std(mse_values) / np.sqrt(len(mse_values))
    return mean_mse, se_mse

def normalize_steps_to_epochs(steps: List[int], total_epochs: int) -> List[float]:
    """Normalize steps to epochs (0 to total_epochs)."""
    max_step = max(steps)
    return [step * total_epochs / max_step for step in steps]

def load_training_progression(results_dir: str, approach: str) -> Dict[str, Any]:
    """Load progression data for a specific training approach."""
    results = {
        'steps': [],
        'mse': [],
        'mse_se': [],
        'rewards': [],
        'reward_se': []
    }
    
    # Determine total epochs based on approach
    total_epochs = 6 if approach in ['SFT', 'Centaur'] else 3
    
    print(f"\nChecking directory: {results_dir}")
    if not os.path.exists(results_dir):
        print(f"Directory does not exist: {results_dir}")
        return results
    
    # List all items in the directory
    items = os.listdir(results_dir)
    print(f"Found {len(items)} items in directory:")
    for item in items:
        print(f"  - {item}")
    
    # Process checkpoint results
    checkpoint_found = False
    all_steps = []  # Track all steps found
    for item in items:
        if item.startswith("checkpoint_"):
            try:
                # Handle decimal numbers in checkpoint names (e.g., checkpoint_0.0)
                step = float(item.split("_")[1])  # Convert to float to handle decimal numbers
                all_steps.append(step)  # Track this step
                checkpoint_dir = os.path.join(results_dir, item)
                print(f"\nProcessing checkpoint: {item}")
                print(f"Step number: {step}")
                
                if os.path.isdir(checkpoint_dir):
                    # Get all timestamp directories
                    timestamps = os.listdir(checkpoint_dir)
                    print(f"Found {len(timestamps)} timestamps in checkpoint:")
                    for ts in timestamps:
                        print(f"  - {ts}")
                    
                    if timestamps:
                        # Process all timestamps and aggregate results
                        all_rewards = []
                        for timestamp in timestamps:
                            results_file = os.path.join(checkpoint_dir, timestamp, "detailed_results.jsonl")
                            print(f"Looking for results file: {results_file}")
                            
                            if os.path.exists(results_file):
                                print("Found results file, processing...")
                                with open(results_file, 'r') as f:
                                    for line in f:
                                        result = json.loads(line)
                                        for sample in result['samples']:
                                            if 'reward' in sample:
                                                reward = sample['reward']
                                                # Check if reward is a valid number (not NaN or inf)
                                                if isinstance(reward, (int, float)) and not np.isnan(reward) and not np.isinf(reward):
                                                    all_rewards.append(reward)
                                                else:
                                                    print(f"Warning: Invalid reward value found: {reward}")
                        
                        if all_rewards:
                            print(f"Found {len(all_rewards)} valid rewards across all timestamps")
                            mse, se = calculate_mse_stats(all_rewards)
                            mean_reward = np.mean(all_rewards)
                            reward_se = np.std(all_rewards) / np.sqrt(len(all_rewards))
                            
                            results['steps'].append(step)
                            results['mse'].append(mse)
                            results['mse_se'].append(se)
                            results['rewards'].append(mean_reward)
                            results['reward_se'].append(reward_se)
                            checkpoint_found = True
                        else:
                            print("No valid rewards found in any results file")
                    else:
                        print(f"Not a directory: {checkpoint_dir}")
            except (ValueError, IndexError) as e:
                print(f"Could not extract step number from {item}: {e}")
                continue
    
    # Print summary of steps found vs processed
    print("\nStep Summary:")
    print(f"Total steps found in directory: {len(all_steps)}")
    print(f"Steps with valid data: {len(results['steps'])}")
    if all_steps:
        print("All steps found:", sorted(all_steps))
        print("Steps with valid data:", sorted(results['steps']))
        missing_steps = set(all_steps) - set(results['steps'])
        if missing_steps:
            print("Missing steps (no valid data):", sorted(missing_steps))
    
    if not checkpoint_found:
        print(f"Warning: No valid checkpoint data found for {approach} in {results_dir}")
        return results
    
    # Sort results by step number
    if results['steps']:
        print(f"\nFound {len(results['steps'])} valid checkpoints")
        # Create a list of tuples for sorting
        sorted_data = sorted(zip(results['steps'], results['mse'], results['mse_se'], 
                               results['rewards'], results['reward_se']))
        # Unpack sorted data
        results['steps'], results['mse'], results['mse_se'], \
        results['rewards'], results['reward_se'] = zip(*sorted_data)
        # Convert back to lists
        results = {k: list(v) for k, v in results.items()}
        # Normalize steps to epochs
        results['epochs'] = normalize_steps_to_epochs(results['steps'], total_epochs)
    else:
        print(f"Warning: No steps found for {approach} in {results_dir}")
        results['epochs'] = []
    
    return results

def plot_progression(results: Dict[str, Dict[str, Any]], save_path: Optional[str] = None):
    """Create plots showing MSE progression for all training approaches."""
    plt.figure(figsize=(12, 6))
    
    # Define elegant colors for each approach
    colors = {
        'GRPO': '#2E86C1',  # Deep blue
        'SFT': '#E74C3C',   # Deep red
        'Centaur': '#27AE60' # Deep green
    }
    
    # Define marker styles
    markers = {
        'GRPO': 'o',  # Circle
        'SFT': 's',   # Square
        'Centaur': '^' # Triangle
    }
    
    # Plot each approach
    for approach, data in results.items():
        if data['steps']:  # Only plot if we have data
            plt.errorbar(data['epochs'], data['mse'], yerr=data['mse_se'],
                        fmt=markers[approach], color=colors[approach], 
                        label=approach, capsize=5, markersize=8,
                        markeredgecolor='white', markeredgewidth=1)
    
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('MSE (1 - Reward)', fontsize=12)
    plt.title('MSE Progression Across Training Approaches', fontsize=14, pad=20)
    
    # Customize legend
    plt.legend(fontsize=10, framealpha=0.9, loc='upper right')
    
    # Customize grid
    plt.grid(True, alpha=0.2, linestyle='--')
    
    # Customize ticks
    plt.tick_params(axis='both', which='major', labelsize=10)
    
    # Adjust layout
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()
    
def analyze_complexity(complexity_file: str, results: Dict[str, Any]) -> None:
    """Analyze complexity scores and create visualizations."""
    # Load complexity scores
    with open(complexity_file, 'r') as f:
        data = json.load(f)
        
    # Create figures directory if it doesn't exist
    figures_dir = os.path.join("./results", "figures")
    os.makedirs(figures_dir, exist_ok=True)
    
    # Set consistent style for all plots
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.figsize': (8, 6),
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    
    # Define consistent color palette
    colors = {
        'complexity': '#2E86C1',  # Deep blue
        'rank': '#E74C3C',        # Deep red
        'scatter': '#34495E',     # Dark gray
        'trend': '#C0392B',       # Dark red
    }
    
    # Extract complexity scores and ranks for each checkpoint
    checkpoint_scores = defaultdict(list)
    checkpoint_ranks = defaultdict(list)
    
    # Store raw points for MSE vs Complexity/Rank analysis
    raw_complexity_scores = []
    raw_ranks = []
    raw_mse = []
    
    # Collect data for each question and checkpoint
    for question_id, question_data in data.items():
        for checkpoint, scores in question_data['model_scores'].items():
            checkpoint_scores[checkpoint].append(scores['complexity_score'])
            checkpoint_ranks[checkpoint].append(scores['rank'])
            
            # Store raw points for MSE vs Complexity/Rank analysis
            step = float(checkpoint.split('_')[1])
            # Find the closest MSE value for this step
            mse_idx = np.argmin(np.abs(np.array(results['GRPO']['steps']) - step))
            if mse_idx < len(results['GRPO']['mse']):
                raw_complexity_scores.append(scores['complexity_score'])
                raw_ranks.append(scores['rank'])
                raw_mse.append(results['GRPO']['mse'][mse_idx])
    
    if not checkpoint_scores:
        print("No complexity scores found")
        return
    
    # Plot complexity score distribution for each checkpoint
    checkpoints = sorted(checkpoint_scores.keys(), key=lambda x: float(x.split('_')[1]))
    complexity_means = []
    complexity_stds = []
    steps = []
    
    for checkpoint in checkpoints:
        scores = checkpoint_scores[checkpoint]
        step = float(checkpoint.split('_')[1])
        steps.append(step)
        complexity_means.append(np.mean(scores))
        complexity_stds.append(np.std(scores) / np.sqrt(len(scores)))
    
    # Create and save complexity score progression plot
    plt.figure()
    plt.errorbar(steps, complexity_means, yerr=complexity_stds, 
                fmt='o', color=colors['complexity'], 
                markersize=8, capsize=4, capthick=1.5,
                elinewidth=1.5, alpha=0.8,
                label='Mean Complexity')
    plt.xlabel('Training Step')
    plt.ylabel('Complexity Score (Higher = Harder to Understand)')
    plt.title('Complexity Score Progression Over Training')
    plt.legend(framealpha=0.9)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'complexity_score_progression.png'))
    plt.close()
    
    # Plot rank distribution for each checkpoint
    rank_means = []
    rank_stds = []
    
    for checkpoint in checkpoints:
        ranks = checkpoint_ranks[checkpoint]
        rank_means.append(np.mean(ranks))
        rank_stds.append(np.std(ranks) / np.sqrt(len(ranks)))
    
    # Create and save rank progression plot
    plt.figure()
    plt.errorbar(steps, rank_means, yerr=rank_stds,
                fmt='o', color=colors['rank'],
                markersize=8, capsize=4, capthick=1.5,
                elinewidth=1.5, alpha=0.8,
                label='Mean Rank')
    plt.xlabel('Training Step')
    plt.ylabel('Complexity Rank (1 = Easiest, N = Hardest)')
    plt.title('Complexity Rank Progression Over Training')
    plt.legend(framealpha=0.9)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'complexity_rank_progression.png'))
    plt.close()
    
    # Create MSE vs Complexity scatter plots using raw points
    if raw_mse and raw_complexity_scores:
        # Plot MSE vs Complexity Score
        plt.figure()
        plt.scatter(raw_mse, raw_complexity_scores, 
                   color=colors['scatter'], alpha=0.4, s=30)
        
        # Add quadratic trend line
        z = np.polyfit(raw_mse, raw_complexity_scores, 2)
        p = np.poly1d(z)
        
        x_smooth = np.linspace(min(raw_mse), max(raw_mse), 100)
        plt.plot(x_smooth, p(x_smooth), 
                color=colors['trend'], linestyle='-', linewidth=2, alpha=0.8,
                label=f'Quadratic fit (a={z[0]:.3f}, b={z[1]:.3f}, c={z[2]:.3f})')
        
        plt.xlabel('MSE (1 - Reward)')
        plt.ylabel('Complexity Score (Higher = Harder to Understand)')
        plt.title('MSE vs Complexity Score')
        plt.legend(framealpha=0.9)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'mse_vs_complexity_score.png'))
        plt.close()
        
        # Print correlation statistics
        correlation = np.corrcoef(raw_mse, raw_complexity_scores)[0, 1]
        print(f"\nCorrelation between MSE and Complexity Score: {correlation:.3f}")
        
        # Print R-squared value
        y_pred = p(raw_mse)
        r_squared = 1 - np.sum((raw_complexity_scores - y_pred) ** 2) / np.sum((raw_complexity_scores - np.mean(raw_complexity_scores)) ** 2)
        print(f"R-squared value: {r_squared:.3f}")
        
        # Plot MSE vs Rank
        plt.figure()
        plt.scatter(raw_mse, raw_ranks, 
                   color=colors['scatter'], alpha=0.4, s=30)
        
        # Add quadratic trend line
        z = np.polyfit(raw_mse, raw_ranks, 2)
        p = np.poly1d(z)
        
        x_smooth = np.linspace(min(raw_mse), max(raw_mse), 100)
        plt.plot(x_smooth, p(x_smooth), 
                color=colors['trend'], linestyle='-', linewidth=2, alpha=0.8,
                label=f'Quadratic fit (a={z[0]:.3f}, b={z[1]:.3f}, c={z[2]:.3f})')
        
        plt.xlabel('MSE (1 - Reward)')
        plt.ylabel('Complexity Rank (1 = Easiest, N = Hardest)')
        plt.title('MSE vs Complexity Rank')
        plt.legend(framealpha=0.9)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'mse_vs_complexity_rank.png'))
        plt.close()
        
        # Print correlation statistics
        correlation = np.corrcoef(raw_mse, raw_ranks)[0, 1]
        print(f"\nCorrelation between MSE and Complexity Rank: {correlation:.3f}")
        
        # Print R-squared value
        y_pred = p(raw_mse)
        r_squared = 1 - np.sum((raw_ranks - y_pred) ** 2) / np.sum((raw_ranks - np.mean(raw_ranks)) ** 2)
        print(f"R-squared value: {r_squared:.3f}")

def main():
    # Define paths for each approach
    base_path = "./results/eval_results"
    approaches = {
        'GRPO': os.path.join(base_path, 'GRPO'),
        'SFT': os.path.join(base_path, 'SFT'),
        'Centaur': os.path.join(base_path, 'Centaur')
    }
    
    # Create figures directory if it doesn't exist
    figures_dir = os.path.join("./results", "figures")
    os.makedirs(figures_dir, exist_ok=True)
    
    # Check if base directory exists
    if not os.path.exists(base_path):
        print(f"Error: Base directory not found: {base_path}")
        print("Current working directory:", os.getcwd())
        return
    
    # Load progression data for each approach
    all_results = {}
    for approach, path in approaches.items():
        print(f"\nLoading {approach} progression data...")
        if not os.path.exists(path):
            print(f"Warning: Directory not found for {approach}: {path}")
            continue
        all_results[approach] = load_training_progression(path, approach)
    
    # Check if we have any valid results
    if not any(results['steps'] for results in all_results.values()):
        print("\nError: No valid progression data found for any approach")
        return
    
    # Plot progression
    save_path = os.path.join(figures_dir, 'training_progression.png')
    plot_progression(all_results, save_path)
    
    # Handle complexity analysis
    complexity_file = os.path.join("./results/complexity", "complexity_results.json")
    
    if os.path.exists(complexity_file):
        print("\nAnalyzing complexity scores...")
        analyze_complexity(complexity_file, all_results)
    else:
        print(f"\nWarning: Complexity file not found: {complexity_file}")

if __name__ == "__main__":
    main()