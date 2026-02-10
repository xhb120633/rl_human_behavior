import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from typing import Dict, List, Any
import re
from tqdm import tqdm
import statsmodels.api as sm
from statsmodels.formula.api import ols
import random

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

def format_reward_func(completions, bRate, **kwargs):
    """Calculate format rewards without logging."""
    rewards = []
    pattern = r"```json\s*({[\s\S]*?})\s*```"

    for resp, ans in zip(completions, bRate):
        matches = list(re.finditer(pattern, resp, re.DOTALL))
        rew = 0.0
        if matches:
            # component 1: number of JSON should be 1
            if len(matches)==1:
                rew += 0.25
            # component 2: first JSON should be far away from the beginning of the text
            first_pos = matches[0].start()
            if first_pos>=500:
                rew += 0.25
        rewards.append(rew)
    return rewards

def prediction_reward_func(completions, bRate, bRate_std, **kwargs):
    """Calculate prediction rewards without logging."""
    rewards = []
    pattern = r"```json\s*({[\s\S]*?})\s*```"

    for resp, ans in zip(completions, bRate):
        matches = list(re.finditer(pattern, resp, re.DOTALL))
        rew = 0.0
        if matches:
            try:
                json_str = matches[0].group(1)
                parsed_data = json.loads(json_str)
                p_A = parsed_data["option_A"]/100
                p_B = parsed_data["option_B"]/100
                if abs(p_A + p_B - 1.0)<=1e-2 and 0.0 <= p_A <= 1.0 and 0.0 <= p_B <= 1.0:
                    abs_err = abs(p_B-ans)
                    rew = 1.0-abs_err
            except Exception:
                pass
        rewards.append(rew)
    return rewards

def load_results(results_dir: str, model_type: str) -> Dict[str, Any]:
    """Load results from a specific model type."""
    results = {}
    
    # For base and GRPO models, use checkpoint-based loading
    if model_type in ['base', 'GRPO']:
        base_path = os.path.join(results_dir, 'GRPO')
        if not os.path.exists(base_path):
            raise ValueError(f"GRPO directory not found: {base_path}")
            
        # Find all checkpoint directories
        checkpoint_dirs = [d for d in os.listdir(base_path) 
                         if os.path.isdir(os.path.join(base_path, d)) 
                         and d.startswith('checkpoint_')]
        
        if not checkpoint_dirs:
            raise ValueError(f"No checkpoint directories found in {base_path}")
        
        # Extract step numbers and find the target step
        step_numbers = []
        for d in checkpoint_dirs:
            try:
                step_num = int(d.split('_')[1])
                step_numbers.append(step_num)
            except (IndexError, ValueError):
                continue
        
        if not step_numbers:
            raise ValueError("No valid checkpoint step numbers found")
        
        # Use step 0 for base model, last step for GRPO
        target_step = 0 if model_type == 'base' else max(step_numbers)
        checkpoint_dir = os.path.join(base_path, f"checkpoint_{target_step}")
        print(f"Using checkpoint: checkpoint_{target_step}")
        
    else:  # For injected CoT models
        # Map model type to correct folder name
        folder_map = {
            'base_model_with_injected_CoT': 'Base_model_with_injected_CoT',
            'GRPO_with_injected_CoT': 'GRPO_model_with_injected_CoT'
        }
        folder_name = folder_map.get(model_type)
        if not folder_name:
            raise ValueError(f"Unknown model type: {model_type}")
            
        base_path = os.path.join(results_dir, 'ablation', folder_name)
        if not os.path.exists(base_path):
            raise ValueError(f"Model directory not found: {base_path}")
        checkpoint_dir = base_path
    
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
            question_id = result['question_id']
            results[question_id] = result
    
    return results

def process_results(base_results: Dict[str, Any], grpo_results: Dict[str, Any], 
                   base_cot_results: Dict[str, Any], grpo_cot_results: Dict[str, Any]) -> pd.DataFrame:
    """Process and compare results between all four models."""
    data = []
    print(f"\nProcessing results for all four models...")
    
    # Check if CoT data is identical between base and GRPO
    print("\nChecking for identical data between base and GRPO models...")
    identical_cot_count = 0
    identical_completion_count = 0
    total_count = 0
    
    for question_id in base_results.keys():
        # Check if question exists in all results
        if not all(q_id in results for q_id, results in [
            (question_id, base_results),
            (question_id, grpo_results),
            (question_id, base_cot_results),
            (question_id, grpo_cot_results)
        ]):
            continue
            
        total_count += 1
        
        # Compare CoT data
        base_cot = base_cot_results[question_id]
        grpo_cot = grpo_cot_results[question_id]
        
        if base_cot.get('injected_cot') == grpo_cot.get('injected_cot'):
            identical_cot_count += 1
            
        if base_cot.get('completion') == grpo_cot.get('completion'):
            identical_completion_count += 1
    
    print(f"Found {identical_cot_count} out of {total_count} questions with identical injected CoT")
    print(f"Found {identical_completion_count} out of {total_count} questions with identical completion")
    
    if identical_cot_count == total_count:
        print("WARNING: All injected CoT data is identical between base and GRPO models!")
    if identical_completion_count == total_count:
        print("WARNING: All completion data is identical between base and GRPO models!")
    
    for question_id in base_results.keys():
        # Check if question exists in all results
        if not all(q_id in results for q_id, results in [
            (question_id, base_results),
            (question_id, grpo_results),
            (question_id, base_cot_results),
            (question_id, grpo_cot_results)
        ]):
            continue
            
        # Get best samples based on reward
        def get_best_sample(result, is_cot=False):
            if not result:
                return None
                
            if is_cot:
                # For CoT models, extract option_B directly from completion
                completion = result.get('completion', '')
                
                try:
                    # Find the number after "option_B"
                    match = re.search(r'"option_B":\s*(\d+)', completion)
                    if match:
                        option_b = int(match.group(1))
                        return {
                            'metadata': {
                                'model_brate': option_b / 100,  # Convert percentage to decimal
                                'human_brate': result.get('bRate', 0)  # Use bRate as ground truth
                            }
                        }
                except Exception as e:
                    pass
                return None
            else:
                # For base and GRPO models, get the best sample from the samples list
                if 'samples' in result and result['samples']:
                    try:
                        return max(result['samples'], key=lambda x: x.get('reward', float('-inf')))
                    except Exception as e:
                        return None
                return None
        
        base_best = get_best_sample(base_results[question_id], is_cot=False)
        grpo_best = get_best_sample(grpo_results[question_id], is_cot=False)
        base_cot_best = get_best_sample(base_cot_results[question_id], is_cot=True)
        grpo_cot_best = get_best_sample(grpo_cot_results[question_id], is_cot=True)
        
        if not all(sample for sample in [base_best, grpo_best, base_cot_best, grpo_cot_best]):
            continue
        
        # Get ground truth and model predictions from metadata
        base_metadata = base_best.get('metadata', {})
        ground_truth = base_metadata.get('human_brate')
        if ground_truth is None:
            continue
        
        # Calculate MSE for all models
        base_mse = (ground_truth - base_metadata.get('model_brate', 0)) ** 2
        grpo_mse = (ground_truth - grpo_best.get('metadata', {}).get('model_brate', 0)) ** 2
        base_cot_mse = (ground_truth - base_cot_best.get('metadata', {}).get('model_brate', 0)) ** 2
        grpo_cot_mse = (ground_truth - grpo_cot_best.get('metadata', {}).get('model_brate', 0)) ** 2
        
        data.append({
            'question_id': question_id,
            'base_mse': base_mse,
            'grpo_mse': grpo_mse,
            'base_cot_mse': base_cot_mse,
            'grpo_cot_mse': grpo_cot_mse,
            'ground_truth': ground_truth
        })
    
    print(f"Successfully processed {len(data)} questions")
    return pd.DataFrame(data)

def plot_comparison(df: pd.DataFrame, save_dir: str):
    """Create grouped bar plot with connected dots for each question."""
    print(f"\nCreating plot with {len(df)} data points...")
    
    # Save processed data to CSV
    data_path = os.path.join(save_dir, 'processed_data.csv')
    df.to_csv(data_path, index=False)
    print(f"Processed data saved to {data_path}")
    
    # Reshape data to long format
    long_df = pd.DataFrame({
        'MSE': pd.concat([
            df['base_mse'],
            df['base_cot_mse'],
            df['grpo_mse'],
            df['grpo_cot_mse']
        ], ignore_index=True),
        'Model': (['Base'] * len(df) + ['Base'] * len(df) + ['GRPO'] * len(df) + ['GRPO'] * len(df)),
        'CoT': (['No'] * len(df) + ['Yes'] * len(df) + ['No'] * len(df) + ['Yes'] * len(df))
    })
    
    # Fit two-way ANOVA
    model = ols('MSE ~ C(Model) * C(CoT)', data=long_df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print(anova_table)
    
    # Set style for NeurIPS submission
    plt.style.use('seaborn-v0_8')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.figsize': (10, 6),
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.grid': False
    })
    
    try:
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculate means and standard errors
        means = {
            'Base': df['base_mse'].mean(),
            'Base+CoT': df['base_cot_mse'].mean(),
            'GRPO': df['grpo_mse'].mean(),
            'GRPO+CoT': df['grpo_cot_mse'].mean()
        }
        
        sems = {
            'Base': df['base_mse'].std() / np.sqrt(len(df)),
            'Base+CoT': df['base_cot_mse'].std() / np.sqrt(len(df)),
            'GRPO': df['grpo_mse'].std() / np.sqrt(len(df)),
            'GRPO+CoT': df['grpo_cot_mse'].std() / np.sqrt(len(df))
        }
        
        # Set up bar positions
        x = np.arange(2)  # Two groups: Base and GRPO
        width = 0.35  # Width of bars
        
        # Plot bars
        bars1 = ax.bar(x - width/2, [means['Base'], means['GRPO']], 
                      width, yerr=[sems['Base'], sems['GRPO']],
                      label='Without CoT', color='#1f77b4', capsize=5)
        bars2 = ax.bar(x + width/2, [means['Base+CoT'], means['GRPO+CoT']], 
                      width, yerr=[sems['Base+CoT'], sems['GRPO+CoT']],
                      label='With CoT', color='#ff7f0e', capsize=5)
        
        # Plot individual points and connect them
        for i in range(len(df)):
            # Add slight horizontal jitter
            jitter = np.random.uniform(-0.02, 0.02, 4)
            
            # Plot points
            ax.scatter([0 - width/2 + jitter[0]], [df['base_mse'].iloc[i]], 
                      color='#1f77b4', alpha=0.3, s=20, zorder=2)
            ax.scatter([0 + width/2 + jitter[1]], [df['base_cot_mse'].iloc[i]], 
                      color='#ff7f0e', alpha=0.3, s=20, zorder=2)
            ax.scatter([1 - width/2 + jitter[2]], [df['grpo_mse'].iloc[i]], 
                      color='#1f77b4', alpha=0.3, s=20, zorder=2)
            ax.scatter([1 + width/2 + jitter[3]], [df['grpo_cot_mse'].iloc[i]], 
                      color='#ff7f0e', alpha=0.3, s=20, zorder=2)
            
            # Connect points
            ax.plot([0 - width/2, 0 + width/2], 
                   [df['base_mse'].iloc[i], df['base_cot_mse'].iloc[i]], 
                   '--', color='gray', alpha=0.2, linewidth=0.5, zorder=1)
            ax.plot([1 - width/2, 1 + width/2], 
                   [df['grpo_mse'].iloc[i], df['grpo_cot_mse'].iloc[i]], 
                   '--', color='gray', alpha=0.2, linewidth=0.5, zorder=1)
        
        # Customize the plot
        ax.set_ylabel('MSE', fontsize=14)
        ax.set_title('Model Performance Comparison', fontsize=16, pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(['Base Model', 'GRPO Model'])
        ax.legend()
        
        # Remove grid and set white background
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Save plot
        plot_path = os.path.join(save_dir, 'model_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Plot saved to {plot_path}")
        
    except Exception as e:
        print(f"Error creating comparison plot: {str(e)}")
        raise

def load_random_results(results_dir: str) -> Dict[int, Dict[str, Any]]:
    """Load results from random ablation study."""
    random_results = {}
    
    # Find the random ablation directory
    random_path = os.path.join(results_dir, 'ablation', 'random')
    if not os.path.exists(random_path):
        raise ValueError(f"Random ablation directory not found: {random_path}")
    
    # Find the latest timestamp directory
    timestamp_dirs = [d for d in os.listdir(random_path) 
                     if os.path.isdir(os.path.join(random_path, d))]
    if not timestamp_dirs:
        raise ValueError(f"No timestamp directories found in {random_path}")
    
    latest_timestamp = max(timestamp_dirs)
    base_dir = os.path.join(random_path, latest_timestamp)
    
    # Load results for each number of dropped thoughts (1-7)
    for num_dropped in range(1, 8):  # 1 to 7
        drop_dir = os.path.join(base_dir, f"drop_{num_dropped}_thoughts")
        results_file = os.path.join(drop_dir, "detailed_results.jsonl")
        
        if not os.path.exists(results_file):
            continue
        
        # Load all results at once
        results = {}
        with open(results_file, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        result = json.loads(line)
                        question_id = result['question_id']
                        results[question_id] = result
                    except json.JSONDecodeError:
                        continue
        
        random_results[num_dropped] = results
    
    return random_results

def process_random_results(random_results: Dict[int, Dict[str, Any]], grpo_results: Dict[str, Any]) -> pd.DataFrame:
    """Process random ablation results and calculate MSE for each number of dropped thoughts."""
    data = []
    
    def extract_json_from_completion(cot_text: str, completion_text: str) -> dict:
        """Extract JSON from the completion, handling cases where JSON starts without markers."""
        try:
            # First try to extract just the numbers
            # Look for pattern: number,"option_B": number
            number_pattern = r'(\d+)\s*,\s*"option_B"\s*:\s*(\d+)'
            matches = list(re.finditer(number_pattern, completion_text))
            if matches:
                last_match = matches[-1]
                option_b = int(last_match.group(2))
                return {"option_B": option_b}
            
            # Try to find just the option_B number
            option_b_pattern = r'"option_B"\s*:\s*(\d+)'
            option_b_match = re.search(option_b_pattern, completion_text)
            if option_b_match:
                option_b_value = int(option_b_match.group(1))
                return {"option_B": option_b_value}
            
        except Exception:
            pass
        return None

    # Process random ablation results
    for num_dropped, results in random_results.items():
        print(f"\nProcessing ablation level {num_dropped}")
        
        json_parse_errors = 0
        valid_samples = 0
        
        for question_id, result in results.items():
            try:
                # Get the ground truth directly from the result
                ground_truth = result.get('bRate', None)
                if ground_truth is None:
                    continue
                
                # Get the injected CoT and completion_reasoning
                injected_cot = result.get('injected_cot', '')
                completion = result.get('completion_reasoning', '')
                
                prediction = extract_json_from_completion(injected_cot, completion)
                
                if prediction is None:
                    json_parse_errors += 1
                    continue
                
                model_brate = prediction.get('option_B', 0) / 100
                
                # Calculate MSE
                mse = (ground_truth - model_brate) ** 2
                
                data.append({
                    'question_id': question_id,
                    'num_dropped': num_dropped,
                    'mse': mse,
                    'ground_truth': ground_truth,
                    'num_dropped_thoughts': result.get('num_dropped_thoughts', 0),
                    'total_thoughts': result.get('total_thoughts', 0),
                    'remaining_thoughts': result.get('remaining_thoughts', 0)
                })
                valid_samples += 1
                
            except Exception:
                json_parse_errors += 1
                continue
        
        print(f"  Valid samples: {valid_samples}/{len(results)}")
    
    print(f"\nTotal processed: {len(data)}")
    return pd.DataFrame(data)

def get_num_dropped_col(stats):
    for col in stats.columns:
        if (isinstance(col, tuple) and col[0] == 'num_dropped') or col == 'num_dropped':
            return col
    raise KeyError("Could not find 'num_dropped' column in stats DataFrame.")

def get_col(stats, col_name):
    for col in stats.columns:
        if (isinstance(col, tuple) and col[0] == col_name) or col == col_name:
            return col
    raise KeyError(f"Could not find '{col_name}' column in stats DataFrame.")

def plot_random_ablation(df: pd.DataFrame, save_dir: str, grpo_mse_series=None):
    """Create error bar plot showing MSE vs number of dropped thoughts, including step 0 (original)."""
    print(f"\nProcessing random ablation data with {len(df)} points...")
    
    # Calculate mean and standard error for each number of dropped thoughts
    stats = df.groupby('num_dropped').agg({
        'mse': ['mean', 'std', 'count'],
        'total_thoughts': ['first'],
        'remaining_thoughts': ['first']
    }).reset_index()
    
    stats['sem'] = stats[('mse', 'std')] / np.sqrt(stats[('mse', 'count')])
    
    # Add step 0 from GRPO baseline with correct columns
    if grpo_mse_series is not None:
        print("Adding step 0 from GRPO model results")
        grpo_base_mean = grpo_mse_series.mean()
        grpo_base_std = grpo_mse_series.std()
        grpo_base_count = grpo_mse_series.count()
        grpo_base_sem = grpo_base_std / (grpo_base_count ** 0.5)
        columns = stats.columns
        if isinstance(columns, pd.MultiIndex):
            # Build a dict for the row, using tuples as keys
            step0_dict = {}
            for col in columns:
                if col == ('num_dropped', '') or col == 'num_dropped':
                    step0_dict[col] = 0
                elif col == ('mse', 'mean'):
                    step0_dict[col] = grpo_base_mean
                elif col == ('mse', 'std'):
                    step0_dict[col] = grpo_base_std
                elif col == ('mse', 'count'):
                    step0_dict[col] = grpo_base_count
                elif col == ('sem', '') or col == 'sem':
                    step0_dict[col] = grpo_base_sem
                else:
                    step0_dict[col] = None
            step0_row = pd.DataFrame([step0_dict])
        else:
            # Fallback: single-level columns
            step0_data = []
            for col in columns:
                if col == 'num_dropped':
                    step0_data.append(0)
                elif col == 'mse_mean':
                    step0_data.append(grpo_base_mean)
                elif col == 'mse_std':
                    step0_data.append(grpo_base_std)
                elif col == 'mse_count':
                    step0_data.append(grpo_base_count)
                elif col == 'sem':
                    step0_data.append(grpo_base_sem)
                else:
                    step0_data.append(None)
            step0_row = pd.DataFrame([step0_data], columns=columns)
        # Find the correct column name for num_dropped
        num_dropped_col = get_num_dropped_col(stats)
        sem_col = get_col(stats, 'sem')
        stats = pd.concat([step0_row, stats], ignore_index=True).sort_values(num_dropped_col)
    else:
        print("Warning: No GRPO baseline provided to fill step 0!")
    
    # Save detailed statistics
    stats_path = os.path.join(save_dir, 'random_ablation_stats.csv')
    
    # Prepare stats for saving
    stats_to_save = pd.DataFrame({
        'num_dropped': stats[num_dropped_col],
        'mean_mse': stats[('mse', 'mean')],
        'std_mse': stats[('mse', 'std')],
        'sem_mse': stats[sem_col],
        'sample_count': stats[('mse', 'count')],
        'total_thoughts': stats[('total_thoughts', 'first')],
        'remaining_thoughts': stats[('remaining_thoughts', 'first')]
    })
    stats_to_save.to_csv(stats_path, index=False)
    print(f"Statistics saved to: {stats_path}")
    
    # Debug print to check if step 0 is present and valid
    print("\nDEBUG: stats DataFrame before plotting:")
    print(stats[[num_dropped_col, ('mse', 'mean'), sem_col]])

    # Set style for NeurIPS submission
    plt.style.use('seaborn-v0_8')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.figsize': (10, 6),
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.grid': False
    })

    try:
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot error bars only (no connecting lines)
        ax.errorbar(
            stats[num_dropped_col],
            stats[('mse', 'mean')],
            yerr=stats[sem_col],
            fmt='o',
            capsize=5,
            color='grey',
            ecolor='grey',
            markersize=8,
            label='Mean MSE ± SEM'
        )

        ax.set_xlabel('Number of Dropped Thoughts', fontsize=14)
        ax.set_ylabel('MSE', fontsize=14)
        ax.set_title('Effect of Thought Ablation on Model Performance', fontsize=16, pad=20)
        # Always start x-axis at 0
        ax.set_xticks(range(0, int(stats[num_dropped_col].max()) + 1))

        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend()

        plot_path = os.path.join(save_dir, 'random_ablation.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Plot saved to: {plot_path}")

    except Exception as e:
        print(f"Error creating random ablation plot: {str(e)}")
        raise

def main():
    # Set paths
    results_dir = "./results/eval_results"
    figures_dir = "./results/figures"
    
    # Create figures directory if it doesn't exist
    os.makedirs(figures_dir, exist_ok=True)
    print(f"Figures will be saved to: {figures_dir}")
    
    try:
        # Load results for all four models
        print("\nLoading base model results...")
        base_results = load_results(results_dir, "base")
        print(f"Loaded {len(base_results)} base results")
        
        print("\nLoading GRPO model results...")
        grpo_results = load_results(results_dir, "GRPO")
        print(f"Loaded {len(grpo_results)} GRPO results")
        
        print("\nLoading base model with CoT results...")
        base_cot_results = load_results(results_dir, "base_model_with_injected_CoT")
        print(f"Loaded {len(base_cot_results)} base CoT results")
        
        print("\nLoading GRPO with CoT results...")
        grpo_cot_results = load_results(results_dir, "GRPO_with_injected_CoT")
        print(f"Loaded {len(grpo_cot_results)} GRPO CoT results")
        
        # Load random ablation results
        print("\nLoading random ablation results...")
        random_results = load_random_results(results_dir)
        print(f"Loaded results for {len(random_results)} different numbers of dropped thoughts")
        
        # Process results
        print("\nProcessing results...")
        df = process_results(base_results, grpo_results, base_cot_results, grpo_cot_results)
        print(f"Processed {len(df)} valid results")
        
        # Process random ablation results
        print("\nProcessing random ablation results...")
        random_df = process_random_results(random_results, grpo_results)
        print(f"Processed {len(random_df)} valid random ablation results")
        
        # Create visualizations
        print("\nCreating comparison plot...")
        plot_comparison(df, figures_dir)
        print("Comparison plot created successfully")
        
        print("\nCreating random ablation plot...")
        plot_random_ablation(random_df, figures_dir, df['grpo_mse'])
        print("Random ablation plot created successfully")
        
        print(f"\nAnalysis complete. Check the following files in {figures_dir}:")
        print("- model_comparison.png")
        print("- random_ablation.png")
        print("- processed_data.csv")
        print("- random_ablation_stats.csv")
        
        # Print absolute paths for verification
        print("\nAbsolute paths:")
        print(f"Results directory: {os.path.abspath(results_dir)}")
        print(f"Figures directory: {os.path.abspath(figures_dir)}")
        
        # Check data description
        print("\nData description:")
        print(df['base_mse'].describe())
        print(df['base_cot_mse'].describe())
        print(df['grpo_mse'].describe())
        print(df['grpo_cot_mse'].describe())
        print("\nRandom ablation data description:")
        print(random_df.groupby('num_dropped')['mse'].describe())
        
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        print(f"Error type: {type(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        raise

if __name__ == "__main__":
    main() 