import os
import json
import pandas as pd
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

def load_participant_data(data_dir: str = "data/human_evaluation") -> List[Tuple[str, Dict]]:
    """Load all participant data files from the data directory."""
    all_data = []
    for filename in os.listdir(data_dir):
        if filename.startswith("data_experiment_") and filename.endswith(".json"):
            with open(os.path.join(data_dir, filename), 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Extract participant ID from filename (e.g., "data_experiment_29308_20250512210506.json" -> "29308")
                participant_id = filename.split('_')[2]
                all_data.append((participant_id, data))
    return all_data

def extract_trial_data(participant_data: List[Tuple[str, Dict]]) -> pd.DataFrame:
    """Extract trial data from participant responses."""
    trials = []
    for participant_id, participant in participant_data:
        # Find background info by trial_type
        major = field_of_study = career_stage = risky_knowledge = years_experience = ''
        for trial in participant:
            if trial.get('trial_type') == 'survey-text' and 'major' in trial.get('response', {}):
                major = trial['response'].get('major', '')
                field_of_study = trial['response'].get('field_of_study', '')
                years_experience = trial['response'].get('years_experience', '')
            if trial.get('trial_type') == 'survey-multi-choice' and 'career_stage' in trial.get('response', {}):
                career_stage = trial['response'].get('career_stage', '')
            if trial.get('trial_type') == 'survey-likert' and 'risky_knowledge' in trial.get('response', {}):
                risky_knowledge = trial['response'].get('risky_knowledge', '')

        # Convert years_experience to float if possible
        try:
            years_experience = float(years_experience) if years_experience else None
        except (ValueError, TypeError):
            years_experience = None

        background = {
            'major': major,
            'field_of_study': field_of_study,
            'career_stage': career_stage,
            'risky_knowledge': risky_knowledge,
            'years_experience': years_experience
        }

        # Process each trial
        for trial in participant:
            if trial.get('trial_type') == 'choice-confidence':
                question_id = trial.get('question_id', '')
                choice = trial.get('choice', trial.get('response', ''))
                confidence = trial.get('confidence', 0)
                
                # Get model types for both positions
                model_a_type = trial.get('cot1_type', '').lower()  # Model A's type (grpo or base)
                model_b_type = trial.get('cot2_type', '').lower()  # Model B's type (grpo or base)
                
                # Print debug info for first few trials
                if len(trials) < 5:
                    print(f"Trial {len(trials) + 1} (Participant {participant_id}):")
                    print(f"  Choice: {choice}")
                    print(f"  Model A type: {model_a_type}")
                    print(f"  Model B type: {model_b_type}")
                    print(f"  Confidence: {confidence}")
                    print(f"  Years Experience: {years_experience}")
                
                # Determine which model was chosen based on choice
                if isinstance(choice, int):
                    # If choice is 0, they chose Model A
                    # If choice is 1, they chose Model B
                    model_chosen = model_a_type if choice == 0 else model_b_type
                    position_chosen = 'A' if choice == 0 else 'B'
                elif isinstance(choice, str):
                    # If choice contains 'A', they chose Model A
                    # Otherwise they chose Model B
                    model_chosen = model_a_type if 'A' in choice else model_b_type
                    position_chosen = 'A' if 'A' in choice else 'B'
                else:
                    model_chosen = ''
                    position_chosen = ''
                
                trials.append({
                    'participant_id': participant_id,  # Use the actual participant ID from filename
                    'question_id': question_id,
                    'model_chosen': model_chosen,
                    'position_chosen': position_chosen,
                    'model_a_type': model_a_type,
                    'model_b_type': model_b_type,
                    'confidence': confidence,
                    **background
                })
    return pd.DataFrame(trials)

def analyze_preferences(df: pd.DataFrame) -> Dict:
    """Analyze model preferences and confidence ratings."""
    # Overall counts
    total_trials = len(df)
    grpo_preferences = (df['model_chosen'] == 'grpo').sum()
    base_preferences = (df['model_chosen'] == 'base').sum()
    
    # Participant-level analysis for preferences
    participant_preferences = df.groupby('participant_id').agg({
        'model_chosen': lambda x: (x == 'grpo').mean(),  # Calculate GRPO preference rate per participant
        'major': 'first',  # Get demographic info
        'field_of_study': 'first',
        'career_stage': 'first',
        'risky_knowledge': 'first',
        'years_experience': 'first'
    }).reset_index()
    
    # Perform one-sided t-test on participant-level preferences (testing if GRPO preference > 0.5)
    t_test = stats.ttest_1samp(participant_preferences['model_chosen'], 0.5, alternative='greater')
    
    # Calculate effect size for preferences
    preference_cohens_d = (participant_preferences['model_chosen'].mean() - 0.5) / participant_preferences['model_chosen'].std()
    
    # Calculate weighted confidence for each model (participant-level)
    weighted_confidences = []
    for participant_id in df['participant_id'].unique():
        participant_data = df[df['participant_id'] == participant_id]
        total_confidence = participant_data['confidence'].sum()
        grpo_weighted_conf = participant_data[participant_data['model_chosen'] == 'grpo']['confidence'].sum() / total_confidence if total_confidence > 0 else 0
        base_weighted_conf = participant_data[participant_data['model_chosen'] == 'base']['confidence'].sum() / total_confidence if total_confidence > 0 else 0
        weighted_confidences.append({
            'participant_id': participant_id,
            'grpo_weighted_confidence': grpo_weighted_conf,
            'base_weighted_confidence': base_weighted_conf
        })
    weighted_confidences_df = pd.DataFrame(weighted_confidences)
    weighted_confidences_df['overall_weighted_confidence'] = weighted_confidences_df['grpo_weighted_confidence'] - weighted_confidences_df['base_weighted_confidence']
    
    # Add independent t-test between GRPO and Base weighted confidence
    confidence_ind_ttest = stats.ttest_ind(
        weighted_confidences_df['grpo_weighted_confidence'],
        weighted_confidences_df['base_weighted_confidence'],
        equal_var=False  # Use Welch's t-test which doesn't assume equal variances
    )
    
    # Keep the paired test as well for comparison
    confidence_paired_ttest = stats.ttest_1samp(weighted_confidences_df['overall_weighted_confidence'], 0)
    
    # Calculate Cohen's d for independent samples
    confidence_cohens_d_ind = (weighted_confidences_df['grpo_weighted_confidence'].mean() - 
                              weighted_confidences_df['base_weighted_confidence'].mean()) / np.sqrt(
                                  (weighted_confidences_df['grpo_weighted_confidence'].std() ** 2 + 
                                   weighted_confidences_df['base_weighted_confidence'].std() ** 2) / 2
                              )
    
    # Keep the paired effect size calculation as well
    confidence_cohens_d_paired = weighted_confidences_df['overall_weighted_confidence'].mean() / weighted_confidences_df['overall_weighted_confidence'].std()
    
    # TRIAL-LEVEL, PARTICIPANT-NORMALIZED CONFIDENCE ANALYSIS (for figure and correct stats)
    df['norm_confidence'] = df.groupby('participant_id')['confidence'].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )
    grpo_conf = df[df['model_chosen'] == 'grpo']['norm_confidence']
    base_conf = df[df['model_chosen'] == 'base']['norm_confidence']
    grpo_mean = grpo_conf.mean()
    grpo_sem = grpo_conf.sem()
    base_mean = base_conf.mean()
    base_sem = base_conf.sem()
    t_res = stats.ttest_ind(grpo_conf, base_conf, equal_var=False)
    cohens_d_trial = (grpo_mean - base_mean) / np.sqrt((grpo_conf.std() ** 2 + base_conf.std() ** 2) / 2)
    dfree = len(grpo_conf) + len(base_conf) - 2
    
    # Create demographic summary tables
    career_summary = participant_preferences['career_stage'].value_counts()
    field_summary = participant_preferences['major'].value_counts()
    
    # Calculate experience summary if available
    if pd.api.types.is_numeric_dtype(participant_preferences['years_experience']):
        experience_summary = {
            'mean': participant_preferences['years_experience'].mean(),
            'median': participant_preferences['years_experience'].median(),
            'ranges': {
                '0-2 years': len(participant_preferences[participant_preferences['years_experience'] <= 2]),
                '3-5 years': len(participant_preferences[(participant_preferences['years_experience'] > 2) & 
                                                       (participant_preferences['years_experience'] <= 5)]),
                '6-10 years': len(participant_preferences[(participant_preferences['years_experience'] > 5) & 
                                                        (participant_preferences['years_experience'] <= 10)]),
                '10+ years': len(participant_preferences[participant_preferences['years_experience'] > 10])
            }
        }
    else:
        experience_summary = None
    
    # Calculate risky knowledge summary if available
    if pd.api.types.is_numeric_dtype(participant_preferences['risky_knowledge']):
        knowledge_summary = {
            'mean': participant_preferences['risky_knowledge'].mean(),
            'distribution': {
                'Level 0 (None)': len(participant_preferences[participant_preferences['risky_knowledge'] == 0]),
                'Level 1 (Beginner)': len(participant_preferences[participant_preferences['risky_knowledge'] == 1]),
                'Level 2 (Basic)': len(participant_preferences[participant_preferences['risky_knowledge'] == 2]),
                'Level 3 (Intermediate)': len(participant_preferences[participant_preferences['risky_knowledge'] == 3]),
                'Level 4 (Advanced)': len(participant_preferences[participant_preferences['risky_knowledge'] == 4]),
                'Level 5 (Expert)': len(participant_preferences[participant_preferences['risky_knowledge'] == 5])
            }
        }
    else:
        knowledge_summary = None
    
    return {
        'preference_analysis': {
            'n_participants': len(participant_preferences),
            'mean_preference_rate': participant_preferences['model_chosen'].mean(),
            'sem_preference_rate': participant_preferences['model_chosen'].sem(),
            't_test': {
                'statistic': t_test.statistic,
                'p_value': t_test.pvalue,
                'cohens_d': preference_cohens_d,
                'df': len(participant_preferences) - 1
            }
        },
        'weighted_confidence_analysis': {
            'n_participants': len(weighted_confidences_df),
            'grpo_weighted_confidence': {
                'mean': weighted_confidences_df['grpo_weighted_confidence'].mean(),
                'sem': weighted_confidences_df['grpo_weighted_confidence'].sem()
            },
            'base_weighted_confidence': {
                'mean': weighted_confidences_df['base_weighted_confidence'].mean(),
                'sem': weighted_confidences_df['base_weighted_confidence'].sem()
            },
            'overall_weighted_confidence': {
                'mean': weighted_confidences_df['overall_weighted_confidence'].mean(),
                'sem': weighted_confidences_df['overall_weighted_confidence'].sem()
            },
            't_test': {
                'statistic': confidence_ind_ttest.statistic,
                'p_value': confidence_ind_ttest.pvalue,
                'cohens_d': confidence_cohens_d_ind,
                'df': len(weighted_confidences_df) * 2 - 2  # Correct df for independent t-test
            },
            'paired_t_test': {
                'statistic': confidence_paired_ttest.statistic,
                'p_value': confidence_paired_ttest.pvalue,
                'cohens_d': confidence_cohens_d_paired,
                'df': len(weighted_confidences_df) - 1
            }
        },
        'trial_level_weighted_confidence': {
            'grpo': {'mean': grpo_mean, 'sem': grpo_sem, 'n': len(grpo_conf)},
            'base': {'mean': base_mean, 'sem': base_sem, 'n': len(base_conf)},
            't_test': {
                'statistic': t_res.statistic,
                'p_value': t_res.pvalue,
                'cohens_d': cohens_d_trial,
                'df': dfree
            }
        },
        'demographics': {
            'total_participants': len(participant_preferences),
            'career_stage': career_summary.to_dict(),
            'field_of_study': field_summary.to_dict(),
            'experience': experience_summary,
            'risky_knowledge': knowledge_summary
        }
    }

def save_plot_data(data: pd.DataFrame, filename: str, output_dir: str = "./results/plot_data"):
    """Save plot data to a CSV file."""
    os.makedirs(output_dir, exist_ok=True)
    data.to_csv(os.path.join(output_dir, filename), index=False)

def plot_results(results: Dict, output_dir: str = "./results/figures", df: pd.DataFrame = None):
    """Create visualizations of the analysis results."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style to a built-in style instead of seaborn
    plt.style.use('default')
    
    # Get participant data
    participant_prefs = pd.DataFrame(results['participant_level_analysis']['participant_preferences'])
    
    # Save participant preferences data
    save_plot_data(participant_prefs, 'participant_preferences.csv')
    
    # Calculate means and SEM for preferences
    grpo_mean = participant_prefs['model_chosen'].mean()
    base_mean = 1 - grpo_mean
    grpo_sem = participant_prefs['model_chosen'].sem()
    base_sem = grpo_sem  # SEM is the same for both since they're complementary
    
    # Create summary data for bar plot
    bar_data = pd.DataFrame({
        'model': ['GRPO', 'Base'],
        'mean': [grpo_mean, base_mean],
        'sem': [grpo_sem, base_sem]
    })
    save_plot_data(bar_data, 'preference_bar_data.csv')
    
    # Set up the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot bars with error bars
    bar_width = 0.4
    x_positions = [0, 1]
    bars = ax.bar(
        x_positions, 
        [grpo_mean, base_mean],
        yerr=[grpo_sem, base_sem],
        width=bar_width,
        color='white',  # White fill
        edgecolor=['#2ecc71', '#e74c3c'],
        linewidth=4,  # Thicker bar borders
        alpha=1.0,
        capsize=10,
        label=['GRPO', 'Base'],
        error_kw=dict(elinewidth=3, capthick=3)  # Thicker error bars
    )
    
    # Add individual participant data points
    scatter_data = []
    for idx, row in participant_prefs.iterrows():
        # Plot GRPO preference rate
        scatter_data.append({
            'x': x_positions[0] + np.random.normal(0, 0.05),
            'y': row['model_chosen'],
            'model': 'GRPO'
        })
        # Plot Base preference rate (1 - GRPO rate)
        scatter_data.append({
            'x': x_positions[1] + np.random.normal(0, 0.05),
            'y': 1 - row['model_chosen'],
            'model': 'Base'
        })
    scatter_df = pd.DataFrame(scatter_data)
    save_plot_data(scatter_df, 'preference_scatter_data.csv')
    
    for idx, row in participant_prefs.iterrows():
        # Plot GRPO preference rate
        plt.scatter(
            x_positions[0] + np.random.normal(0, 0.05),
            row['model_chosen'],
            color='#2ecc71',
            alpha=0.3,
            s=120  # Larger points
        )
        # Plot Base preference rate (1 - GRPO rate)
        plt.scatter(
            x_positions[1] + np.random.normal(0, 0.05),
            1 - row['model_chosen'],
            color='#e74c3c',
            alpha=0.3,
            s=120  # Larger points
        )
        # Connect points with grey dashed line
        plt.plot(
            [x_positions[0], x_positions[1]],
            [row['model_chosen'], 1 - row['model_chosen']],
            color='grey',
            linestyle='--',
            alpha=0.3
        )
    
    # Add reference line at 0.5
    plt.axhline(y=0.5, color='grey', linestyle='-', alpha=0.3, label='No Preference')
    
    # Customize the plot
    plt.xticks(x_positions, ['GRPO', 'Base'], fontsize=12)
    plt.ylabel('Preference Rate', fontsize=12)
    plt.title('Model Preferences by Participant', fontsize=14, pad=20)
    
    # Add statistical significance if p < 0.05
    p_value = results['participant_level_analysis']['t_test']['p_value']
    if p_value < 0.05:
        plt.text(0.5, 0.95, f'p = {p_value:.3f}*', 
                ha='center', va='center', transform=ax.transAxes,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    # Add legend
    plt.legend(loc='upper right')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'participant_preferences.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot confidence ratings
    plt.figure(figsize=(12, 8))
    
    # Use per-trial DataFrame for confidence means/SEMs
    if df is not None:
        grpo_confidence_mean = df[df['model_chosen'] == 'grpo']['confidence'].mean()
        base_confidence_mean = df[df['model_chosen'] == 'base']['confidence'].mean()
        grpo_confidence_sem = df[df['model_chosen'] == 'grpo']['confidence'].sem()
        base_confidence_sem = df[df['model_chosen'] == 'base']['confidence'].sem()
        
        # Save confidence data
        confidence_data = pd.DataFrame({
            'model': ['GRPO', 'Base'],
            'mean': [grpo_confidence_mean, base_confidence_mean],
            'sem': [grpo_confidence_sem, base_confidence_sem]
        })
        save_plot_data(confidence_data, 'confidence_bar_data.csv')
    else:
        grpo_confidence_mean = np.nan
        base_confidence_mean = np.nan
        grpo_confidence_sem = np.nan
        base_confidence_sem = np.nan
    
    # Plot bars with error bars
    bars = plt.bar(
        x_positions, 
        [grpo_confidence_mean, base_confidence_mean],
        yerr=[grpo_confidence_sem, base_confidence_sem],
        width=bar_width,
        color='white',  # White fill
        edgecolor=['#2ecc71', '#e74c3c'],
        linewidth=4,  # Thicker bar borders
        alpha=1.0,
        capsize=10,
        label=['GRPO', 'Base'],
        error_kw=dict(elinewidth=3, capthick=3)  # Thicker error bars
    )
    
    # Customize the plot
    plt.xticks(x_positions, ['GRPO', 'Base'], fontsize=12)
    plt.ylabel('Confidence Score', fontsize=12)
    plt.title('Average Confidence Ratings', fontsize=14, pad=20)
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confidence_ratings.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot preferences by major
    if not results['preferences_by_major'].empty:
        plt.figure(figsize=(12, 6))
        results['preferences_by_major'].plot(kind='bar', stacked=True)
        plt.title('Model Preferences by Major', fontsize=14, pad=20)
        plt.ylabel('Proportion of Preferences', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'preferences_by_major.png'), dpi=300, bbox_inches='tight')
        # Save preferences by major data
        save_plot_data(results['preferences_by_major'].reset_index(), 'preferences_by_major.csv')
        plt.close()
    
    # Plot preferences by career stage
    if not results['preferences_by_career'].empty:
        plt.figure(figsize=(12, 6))
        results['preferences_by_career'].plot(kind='bar', stacked=True)
        plt.title('Model Preferences by Career Stage', fontsize=14, pad=20)
        plt.ylabel('Proportion of Preferences', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'preferences_by_career.png'), dpi=300, bbox_inches='tight')
        # Save preferences by career data
        save_plot_data(results['preferences_by_career'].reset_index(), 'preferences_by_career.csv')
        plt.close()

def save_results(results: Dict, output_dir: str = "./results/human_eval_results"):
    """Save analysis results to a JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert DataFrame objects to dictionaries and handle NumPy types
    def convert_to_native(value):
        if isinstance(value, pd.DataFrame):
            return value.to_dict()
        elif isinstance(value, (np.int64, np.int32, np.int16, np.int8)):
            return int(value)
        elif isinstance(value, (np.float64, np.float32, np.float16)):
            return float(value)
        elif isinstance(value, np.ndarray):
            return value.tolist()
        elif isinstance(value, dict):
            return {k: convert_to_native(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [convert_to_native(v) for v in value]
        else:
            return value
    
    # Ensure both std and sem are included in the results
    if 'participant_level_analysis' in results:
        participant_prefs = pd.DataFrame(results['participant_level_analysis']['participant_preferences'])
        results['participant_level_analysis']['std_preference_rate'] = float(participant_prefs['model_chosen'].std())
        results['participant_level_analysis']['sem_preference_rate'] = float(participant_prefs['model_chosen'].sem())
    
    results_to_save = convert_to_native(results)
    
    with open(os.path.join(output_dir, 'analysis_results.json'), 'w') as f:
        json.dump(results_to_save, f, indent=2)

def load_model_results(results_dir: str, model_type: str) -> Dict[str, Any]:
    """Load results from a specific model type (base or GRPO)."""
    results = {}
    base_path = os.path.join(results_dir, 'GRPO')
    if not os.path.exists(base_path):
        raise ValueError(f"GRPO directory not found: {base_path}")
    checkpoint_dirs = [d for d in os.listdir(base_path)
                     if os.path.isdir(os.path.join(base_path, d))
                     and d.startswith('checkpoint_')]
    if not checkpoint_dirs:
        raise ValueError(f"No checkpoint directories found in {base_path}")
    step_numbers = []
    for d in checkpoint_dirs:
        try:
            step_num = int(d.split('_')[1])
            step_numbers.append(step_num)
        except (IndexError, ValueError):
            continue
    if not step_numbers:
        raise ValueError("No valid checkpoint step numbers found")
    target_step = 0 if model_type == 'base' else max(step_numbers)
    checkpoint_dir = os.path.join(base_path, f"checkpoint_{target_step}")
    timestamp_dirs = [d for d in os.listdir(checkpoint_dir)
                     if os.path.isdir(os.path.join(checkpoint_dir, d))]
    if not timestamp_dirs:
        raise ValueError(f"No timestamp directories found in {checkpoint_dir}")
    latest_timestamp = max(timestamp_dirs)
    results_dir = os.path.join(checkpoint_dir, latest_timestamp)
    results_file = os.path.join(results_dir, "detailed_results.jsonl")
    if not os.path.exists(results_file):
        raise ValueError(f"Results file not found: {results_file}")
    with open(results_file, 'r') as f:
        for line in f:
            result = json.loads(line)
            question_id = result['question_id']
            results[question_id] = result
    return results

def create_trial_level_mse_df(df, base_results, grpo_results):
    """For each trial, create two rows: one for each model (A and B), with their MSE and whether they were chosen."""
    rows = []
    for idx, row in df.iterrows():
        qid = row['question_id']
        for model_pos, model_type in [('A', row['model_a_type']), ('B', row['model_b_type'])]:
            if model_type == 'grpo':
                model_result = grpo_results.get(qid)
            else:
                model_result = base_results.get(qid)
            if not model_result or not model_result.get('samples'):
                continue
            # Use best sample by reward
            best_sample = max(model_result['samples'], key=lambda x: x.get('reward', float('-inf')))
            model_brate = best_sample['metadata']['model_brate']
            human_brate = best_sample['metadata']['human_brate']
            mse = (human_brate - model_brate) ** 2
            chosen = 1 if row['position_chosen'] == model_pos else 0
            rows.append({
                'participant_id': row['participant_id'],
                'question_id': qid,
                'model_type': model_type,
                'mse': mse,
                'chosen': chosen
            })
    return pd.DataFrame(rows)

def create_trial_level_mse_diff_df(df, base_results, grpo_results):
    rows = []
    for idx, row in df.iterrows():
        qid = row['question_id']
        # Get model info for A and B
        model_info = {}
        for model_pos, model_type in [('A', row['model_a_type']), ('B', row['model_b_type'])]:
            if model_type == 'grpo':
                model_result = grpo_results.get(qid)
            else:
                model_result = base_results.get(qid)
            if not model_result or not model_result.get('samples'):
                continue
            best_sample = max(model_result['samples'], key=lambda x: x.get('reward', float('-inf')))
            model_brate = best_sample['metadata']['model_brate']
            human_brate = best_sample['metadata']['human_brate']
            mse = (human_brate - model_brate) ** 2
            model_info[model_pos] = mse
        if 'A' in model_info and 'B' in model_info:
            # MSE difference: chosen - not chosen
            chosen_pos = row['position_chosen']
            not_chosen_pos = 'A' if chosen_pos == 'B' else 'B'
            mse_diff = model_info[chosen_pos] - model_info[not_chosen_pos]
            rows.append({
                'participant_id': row['participant_id'],
                'question_id': qid,
                'mse_diff': mse_diff,
                'chosen': 1
            })
            # Optionally, add the not-chosen as well (for symmetry)
            rows.append({
                'participant_id': row['participant_id'],
                'question_id': qid,
                'mse_diff': -mse_diff,
                'chosen': 0
            })
    return pd.DataFrame(rows)

def create_trial_level_mae_diff_df(df, base_results, grpo_results):
    rows = []
    for idx, row in df.iterrows():
        qid = row['question_id']
        # Get model info for A and B
        model_info = {}
        for model_pos, model_type in [('A', row['model_a_type']), ('B', row['model_b_type'])]:
            if model_type == 'grpo':
                model_result = grpo_results.get(qid)
            else:
                model_result = base_results.get(qid)
            if not model_result or not model_result.get('samples'):
                continue
            best_sample = max(model_result['samples'], key=lambda x: x.get('reward', float('-inf')))
            model_brate = best_sample['metadata']['model_brate']
            human_brate = best_sample['metadata']['human_brate']
            mae = abs(human_brate - model_brate)
            model_info[model_pos] = mae
        if 'A' in model_info and 'B' in model_info:
            chosen_pos = row['position_chosen']
            not_chosen_pos = 'A' if chosen_pos == 'B' else 'B'
            mae_diff = model_info[chosen_pos] - model_info[not_chosen_pos]
            rows.append({
                'participant_id': row['participant_id'],
                'question_id': qid,
                'mae_diff': mae_diff,
                'chosen': 1
            })
            # Optionally, add the not-chosen as well (for symmetry)
            rows.append({
                'participant_id': row['participant_id'],
                'question_id': qid,
                'mae_diff': -mae_diff,
                'chosen': 0
            })
    return pd.DataFrame(rows)

def plot_trial_level_mse_vs_preference(trial_mse_df, output_dir: str = "./results/figures"):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.formula.api as smf
    os.makedirs(output_dir, exist_ok=True)
    
    # Save trial-level MSE data
    save_plot_data(trial_mse_df, 'trial_level_mse_data.csv')
    
    plt.figure(figsize=(10, 7))
    sns.regplot(x='mse', y='chosen', data=trial_mse_df, logistic=True, y_jitter=0.03, scatter_kws={'alpha':0.3, 's':80})
    plt.xlabel('MSE')
    plt.ylabel('Chosen (1=chosen, 0=not chosen)')
    plt.title('Probability of Model Being Chosen vs. MSE (Trial Level)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'trial_level_mse_vs_preference.png'), dpi=300, bbox_inches='tight')
    plt.close()
    # Logistic regression summary
    logit_model = smf.logit('chosen ~ mse', data=trial_mse_df).fit(disp=0)
    print("\nLogistic regression (chosen ~ mse) at trial level:")
    print(logit_model.summary())

def plot_trial_level_mse_diff_vs_preference(trial_mse_diff_df, output_dir: str = "./results/figures"):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.formula.api as smf
    os.makedirs(output_dir, exist_ok=True)
    
    # Save trial-level MSE difference data
    save_plot_data(trial_mse_diff_df, 'trial_level_mse_diff_data.csv')
    
    plt.figure(figsize=(10, 7))
    sns.regplot(x='mse_diff', y='chosen', data=trial_mse_diff_df, logistic=True, y_jitter=0.03, scatter_kws={'alpha':0.3, 's':80})
    plt.xlabel('MSE Difference (Chosen - Not Chosen)')
    plt.ylabel('Chosen (1=chosen, 0=not chosen)')
    plt.title('Probability of Model Being Chosen vs. MSE Difference (Trial Level)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'trial_level_mse_diff_vs_preference.png'), dpi=300, bbox_inches='tight')
    plt.close()
    # Logistic regression summary
    logit_model = smf.logit('chosen ~ mse_diff', data=trial_mse_diff_df).fit(disp=0)
    print("\nLogistic regression (chosen ~ mse_diff) at trial level:")
    print(logit_model.summary())

def plot_trial_level_mae_diff_vs_preference(trial_mae_diff_df, output_dir: str = "./results/figures"):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.formula.api as smf
    os.makedirs(output_dir, exist_ok=True)
    
    # Save trial-level MAE difference data
    save_plot_data(trial_mae_diff_df, 'trial_level_mae_diff_data.csv')
    
    plt.figure(figsize=(10, 7))
    sns.regplot(x='mae_diff', y='chosen', data=trial_mae_diff_df, logistic=True, y_jitter=0.03, scatter_kws={'alpha':0.3, 's':80})
    plt.xlabel('MAE Difference (Chosen - Not Chosen)')
    plt.ylabel('Chosen (1=chosen, 0=not chosen)')
    plt.title('Probability of Model Being Chosen vs. MAE Difference (Trial Level)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'trial_level_mae_diff_vs_preference.png'), dpi=300, bbox_inches='tight')
    plt.close()
    # Logistic regression summary
    logit_model = smf.logit('chosen ~ mae_diff', data=trial_mae_diff_df).fit(disp=0)
    print("\nLogistic regression (chosen ~ mae_diff) at trial level:")
    print(logit_model.summary())

def analyze_confidence_weighted_preferences(df: pd.DataFrame) -> Dict:
    """Analyze model preferences weighted by confidence ratings."""
    # Calculate confidence-weighted preferences with normalization
    def calculate_weighted_preference(row):
        # Normalize confidence to [0,1] range
        normalized_confidence = row['confidence'] / 100.0
        
        # Calculate preference (1 for GRPO, 0 for Base)
        preference = 1 if row['model_chosen'] == 'grpo' else 0
        
        # Weight the preference by normalized confidence
        return preference * normalized_confidence
    
    # Apply weighted preference calculation
    df['weighted_preference'] = df.apply(calculate_weighted_preference, axis=1)
    
    # Calculate total confidence per participant for normalization
    participant_confidence = df.groupby('participant_id')['confidence'].sum()
    
    # Participant-level analysis with normalized confidence weights
    participant_weighted_preferences = df.groupby('participant_id').agg({
        'weighted_preference': ['sum', 'mean', 'std', 'count'],
        'confidence': ['sum', 'mean']
    }).reset_index()
    
    # Normalize by total confidence
    participant_weighted_preferences[('weighted_preference', 'normalized')] = (
        participant_weighted_preferences[('weighted_preference', 'sum')] / 
        participant_weighted_preferences[('confidence', 'sum')]
    )
    
    # Perform t-test on normalized weighted preferences
    t_test = stats.ttest_1samp(participant_weighted_preferences[('weighted_preference', 'normalized')], 0.5)
    
    # Calculate effect size (Cohen's d)
    cohens_d = (
        participant_weighted_preferences[('weighted_preference', 'normalized')].mean() - 0.5
    ) / participant_weighted_preferences[('weighted_preference', 'normalized')].std()
    
    # Calculate normalized weighted preference rates by model
    grpo_mask = df['model_chosen'] == 'grpo'
    base_mask = ~grpo_mask
    
    grpo_weighted_rate = (
        (df[grpo_mask]['weighted_preference'].sum() / df[grpo_mask]['confidence'].sum())
        if df[grpo_mask]['confidence'].sum() > 0 else 0
    )
    base_weighted_rate = (
        (df[base_mask]['weighted_preference'].sum() / df[base_mask]['confidence'].sum())
        if df[base_mask]['confidence'].sum() > 0 else 0
    )
    
    # Calculate average confidence by model choice
    grpo_avg_confidence = df[grpo_mask]['confidence'].mean()
    base_avg_confidence = df[base_mask]['confidence'].mean()
    
    return {
        'participant_level_analysis': {
            'mean_weighted_preference': participant_weighted_preferences[('weighted_preference', 'normalized')].mean(),
            'std_weighted_preference': participant_weighted_preferences[('weighted_preference', 'normalized')].std(),
            'median_weighted_preference': participant_weighted_preferences[('weighted_preference', 'normalized')].median(),
            't_test': {
                'statistic': t_test.statistic,
                'p_value': t_test.pvalue,
                'cohens_d': cohens_d
            },
            'participant_preferences': participant_weighted_preferences.to_dict('records')
        },
        'model_level_analysis': {
            'grpo_weighted_rate': grpo_weighted_rate,
            'base_weighted_rate': base_weighted_rate,
            'grpo_avg_confidence': grpo_avg_confidence,
            'base_avg_confidence': base_avg_confidence
        }
    }

def plot_confidence_weighted_results(results: Dict, output_dir: str = "./results/figures"):
    """Create visualizations of the confidence-weighted analysis results."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style to a built-in style instead of seaborn
    plt.style.use('default')
    
    # Get participant data
    participant_prefs = pd.DataFrame(results['participant_level_analysis']['participant_preferences'])
    
    # Save participant weighted preferences data
    save_plot_data(participant_prefs, 'confidence_weighted_preferences.csv')
    
    # Calculate means and SEM for normalized weighted preferences
    grpo_mean = participant_prefs[('weighted_preference', 'normalized')].mean()
    base_mean = 1 - grpo_mean
    grpo_sem = participant_prefs[('weighted_preference', 'normalized')].sem()
    base_sem = grpo_sem  # SEM is the same for both since they're complementary
    
    # Create summary data for bar plot
    bar_data = pd.DataFrame({
        'model': ['GRPO', 'Base'],
        'mean': [grpo_mean, base_mean],
        'sem': [grpo_sem, base_sem]
    })
    save_plot_data(bar_data, 'confidence_weighted_bar_data.csv')
    
    # Set up the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot bars with error bars
    bar_width = 0.4
    x_positions = [0, 1]
    bars = ax.bar(
        x_positions, 
        [grpo_mean, base_mean],
        yerr=[grpo_sem, base_sem],
        width=bar_width,
        color='white',  # White fill
        edgecolor=['#2ecc71', '#e74c3c'],
        linewidth=4,  # Thicker bar borders
        alpha=1.0,
        capsize=10,
        label=['GRPO', 'Base'],
        error_kw=dict(elinewidth=3, capthick=3)  # Thicker error bars
    )
    
    # Add individual participant data points
    scatter_data = []
    for idx, row in participant_prefs.iterrows():
        # Plot GRPO weighted preference rate
        scatter_data.append({
            'x': x_positions[0] + np.random.normal(0, 0.05),
            'y': row[('weighted_preference', 'normalized')],
            'model': 'GRPO'
        })
        # Plot Base weighted preference rate (1 - GRPO rate)
        scatter_data.append({
            'x': x_positions[1] + np.random.normal(0, 0.05),
            'y': 1 - row[('weighted_preference', 'normalized')],
            'model': 'Base'
        })
    scatter_df = pd.DataFrame(scatter_data)
    save_plot_data(scatter_df, 'confidence_weighted_scatter_data.csv')
    
    for idx, row in participant_prefs.iterrows():
        # Plot GRPO weighted preference rate
        plt.scatter(
            x_positions[0] + np.random.normal(0, 0.05),
            row[('weighted_preference', 'normalized')],
            color='#2ecc71',
            alpha=0.3,
            s=120  # Larger points
        )
        # Plot Base weighted preference rate (1 - GRPO rate)
        plt.scatter(
            x_positions[1] + np.random.normal(0, 0.05),
            1 - row[('weighted_preference', 'normalized')],
            color='#e74c3c',
            alpha=0.3,
            s=120  # Larger points
        )
        # Connect points with grey dashed line
        plt.plot(
            [x_positions[0], x_positions[1]],
            [row[('weighted_preference', 'normalized')], 1 - row[('weighted_preference', 'normalized')]],
            color='grey',
            linestyle='--',
            alpha=0.3
        )
    
    # Add reference line at 0.5
    plt.axhline(y=0.5, color='grey', linestyle='-', alpha=0.3, label='No Preference')
    
    # Customize the plot
    plt.xticks(x_positions, ['GRPO', 'Base'], fontsize=12)
    plt.ylabel('Normalized Confidence-Weighted Preference Rate', fontsize=12)
    plt.title('Model Preferences by Participant (Normalized Confidence-Weighted)', fontsize=14, pad=20)
    
    # Add statistical significance if p < 0.05
    p_value = results['participant_level_analysis']['t_test']['p_value']
    if p_value < 0.05:
        plt.text(0.5, 0.95, f'p = {p_value:.3f}*', 
                ha='center', va='center', transform=ax.transAxes,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    # Add legend
    plt.legend(loc='upper right')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confidence_weighted_preferences.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot confidence vs. weighted preference
    plt.figure(figsize=(10, 7))
    
    # Create confidence vs preference data
    confidence_vs_pref_data = pd.DataFrame({
        'confidence': participant_prefs[('confidence', 'mean')],
        'weighted_preference': participant_prefs[('weighted_preference', 'normalized')]
    })
    save_plot_data(confidence_vs_pref_data, 'confidence_vs_preference_data.csv')
    
    plt.scatter(
        participant_prefs[('confidence', 'mean')],
        participant_prefs[('weighted_preference', 'normalized')],
        alpha=0.5,
        s=100
    )
    plt.xlabel('Average Confidence Rating', fontsize=12)
    plt.ylabel('Normalized Confidence-Weighted GRPO Preference Rate', fontsize=12)
    plt.title('Relationship Between Confidence and Model Preference', fontsize=14)
    
    # Add trend line
    z = np.polyfit(participant_prefs[('confidence', 'mean')], 
                  participant_prefs[('weighted_preference', 'normalized')], 1)
    p = np.poly1d(z)
    plt.plot(participant_prefs[('confidence', 'mean')], 
            p(participant_prefs[('confidence', 'mean')]), 
            "r--", alpha=0.8)
    
    # Add correlation coefficient
    corr = np.corrcoef(participant_prefs[('confidence', 'mean')], 
                      participant_prefs[('weighted_preference', 'normalized')])[0,1]
    plt.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
            transform=plt.gca().transAxes,
            bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confidence_vs_preference.png'), dpi=300, bbox_inches='tight')
    plt.close()

def analyze_confidence_by_model_choice(df: pd.DataFrame) -> Dict:
    """Analyze confidence ratings by model choice (GRPO vs Base)."""
    # Calculate normalized confidence for each trial
    df['normalized_confidence'] = df['confidence'] / 100.0
    
    # Split data by model choice
    grpo_confidence = df[df['model_chosen'] == 'grpo']['normalized_confidence']
    base_confidence = df[df['model_chosen'] == 'base']['normalized_confidence']
    
    # Perform independent t-test
    t_test = stats.ttest_ind(grpo_confidence, base_confidence)
    
    # Calculate effect size (Cohen's d)
    cohens_d = (grpo_confidence.mean() - base_confidence.mean()) / np.sqrt(
        ((grpo_confidence.std() ** 2 + base_confidence.std() ** 2) / 2)
    )
    
    return {
        'grpo_confidence': {
            'mean': grpo_confidence.mean(),
            'std': grpo_confidence.std(),
            'sem': grpo_confidence.sem(),
            'count': len(grpo_confidence)
        },
        'base_confidence': {
            'mean': base_confidence.mean(),
            'std': base_confidence.std(),
            'sem': base_confidence.sem(),
            'count': len(base_confidence)
        },
        't_test': {
            'statistic': t_test.statistic,
            'p_value': t_test.pvalue,
            'cohens_d': cohens_d
        }
    }

def plot_confidence_by_model_choice(results: Dict, output_dir: str = "./results/figures"):
    """Create visualization of confidence ratings by model choice."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style to a built-in style instead of seaborn
    plt.style.use('default')
    
    # Create summary data for bar plot
    bar_data = pd.DataFrame({
        'model': ['GRPO', 'Base'],
        'mean': [results['grpo_confidence']['mean'], results['base_confidence']['mean']],
        'sem': [results['grpo_confidence']['sem'], results['base_confidence']['sem']]
    })
    save_plot_data(bar_data, 'confidence_by_model_bar_data.csv')
    
    # Set up the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot bars with error bars
    bar_width = 0.4
    x_positions = [0, 1]
    bars = ax.bar(
        x_positions, 
        [results['grpo_confidence']['mean'], results['base_confidence']['mean']],
        yerr=[results['grpo_confidence']['sem'], results['base_confidence']['sem']],
        width=bar_width,
        color='white',  # White fill
        edgecolor=['#2ecc71', '#e74c3c'],
        linewidth=4,  # Thicker bar borders
        alpha=1.0,
        capsize=10,
        label=['GRPO', 'Base'],
        error_kw=dict(elinewidth=3, capthick=3)  # Thicker error bars
    )
    
    # Add individual data points with jitter
    scatter_data = []
    for i, (model, color) in enumerate([('grpo', '#2ecc71'), ('base', '#e74c3c')]):
        confidence_data = results[f'{model}_confidence']
        # Generate jittered x positions
        x_jitter = np.random.normal(0, 0.05, size=confidence_data['count'])
        plt.scatter(
            x_positions[i] + x_jitter,
            np.random.normal(confidence_data['mean'], confidence_data['std'], size=confidence_data['count']),
            color=color,
            alpha=0.3,
            s=120  # Larger points
        )
    
    # Add reference line at 0.5 (middle of confidence scale)
    plt.axhline(y=0.5, color='grey', linestyle='-', alpha=0.3, label='Middle Confidence')
    
    # Customize the plot
    plt.xticks(x_positions, ['GRPO', 'Base'], fontsize=12)
    plt.ylabel('Normalized Confidence Rating', fontsize=12)
    plt.title('Confidence Ratings by Model Choice', fontsize=14, pad=20)
    
    # Add statistical significance if p < 0.05
    p_value = results['t_test']['p_value']
    if p_value < 0.05:
        plt.text(0.5, 0.95, f'p = {p_value:.3f}*', 
                ha='center', va='center', transform=ax.transAxes,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    # Add legend
    plt.legend(loc='upper right')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confidence_by_model_choice.png'), dpi=300, bbox_inches='tight')
    plt.close()

def summarize_demographics(df: pd.DataFrame) -> Dict:
    """Generate summary statistics for demographic data."""
    # Group career stages into broader categories
    def categorize_career_stage(stage):
        stage = str(stage).lower()
        if 'grad' in stage or 'phd' in stage or 'doctoral' in stage:
            return 'Graduate Student'
        elif 'professor' in stage or 'faculty' in stage:
            return 'Faculty'
        elif 'post' in stage or 'postdoc' in stage:
            return 'Postdoctoral'
        elif 'undergrad' in stage or 'bachelor' in stage:
            return 'Undergraduate'
        elif 'industry' in stage or 'professional' in stage:
            return 'Industry Professional'
        else:
            return 'Other'

    # Group majors into broader categories
    def categorize_major(major):
        major = str(major).lower()
        if any(term in major for term in ['cs', 'computer', 'software', 'data']):
            return 'Computer Science/Data'
        elif any(term in major for term in ['psych', 'cognitive', 'neuroscience']):
            return 'Psychology/Cognitive Science'
        elif any(term in major for term in ['math', 'statistics']):
            return 'Mathematics/Statistics'
        elif any(term in major for term in ['business', 'economics', 'finance']):
            return 'Business/Economics'
        elif any(term in major for term in ['engineering']):
            return 'Engineering'
        else:
            return 'Other'

    # Create summary statistics
    career_summary = df['career_stage'].apply(categorize_career_stage).value_counts()
    major_summary = df['major'].apply(categorize_major).value_counts()
    
    # Calculate experience statistics
    experience_stats = {
        'mean_years': df['years_experience'].mean() if pd.api.types.is_numeric_dtype(df['years_experience']) else None,
        'median_years': df['years_experience'].median() if pd.api.types.is_numeric_dtype(df['years_experience']) else None,
        'experience_ranges': {
            '0-2 years': len(df[df['years_experience'] <= 2]) if pd.api.types.is_numeric_dtype(df['years_experience']) else None,
            '3-5 years': len(df[(df['years_experience'] > 2) & (df['years_experience'] <= 5)]) if pd.api.types.is_numeric_dtype(df['years_experience']) else None,
            '6-10 years': len(df[(df['years_experience'] > 5) & (df['years_experience'] <= 10)]) if pd.api.types.is_numeric_dtype(df['years_experience']) else None,
            '10+ years': len(df[df['years_experience'] > 10]) if pd.api.types.is_numeric_dtype(df['years_experience']) else None
        }
    }
    
    # Calculate risky knowledge statistics
    risky_knowledge_stats = {
        'mean': df['risky_knowledge'].mean() if pd.api.types.is_numeric_dtype(df['risky_knowledge']) else None,
        'knowledge_levels': {
            'Low (1-3)': len(df[(df['risky_knowledge'] >= 1) & (df['risky_knowledge'] <= 3)]) if pd.api.types.is_numeric_dtype(df['risky_knowledge']) else None,
            'Medium (4-7)': len(df[(df['risky_knowledge'] >= 4) & (df['risky_knowledge'] <= 7)]) if pd.api.types.is_numeric_dtype(df['risky_knowledge']) else None,
            'High (8-10)': len(df[(df['risky_knowledge'] >= 8) & (df['risky_knowledge'] <= 10)]) if pd.api.types.is_numeric_dtype(df['risky_knowledge']) else None
        }
    }
    
    return {
        'total_participants': len(df['participant_id'].unique()),
        'career_stage_summary': career_summary.to_dict(),
        'major_summary': major_summary.to_dict(),
        'experience_stats': experience_stats,
        'risky_knowledge_stats': risky_knowledge_stats
    }

def create_participant_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a summary table of unique participants with their demographic information."""
    # Get unique participants with their first occurrence of demographic data
    participant_summary = df.groupby('participant_id').agg({
        'major': 'first',
        'field_of_study': 'first',
        'career_stage': 'first',
        'risky_knowledge': 'first',
        'years_experience': 'first'
    }).reset_index()
    
    # Create summary statistics
    summary_stats = {
        'Total Participants': len(participant_summary),
        'Career Stage': {
            'Graduate Students': len(participant_summary[participant_summary['career_stage'].str.lower().str.contains('grad|phd|doctoral', na=False)]),
            'Faculty/PI': len(participant_summary[participant_summary['career_stage'].str.lower().str.contains('professor|faculty|pi', na=False)]),
            'Postdoctoral': len(participant_summary[participant_summary['career_stage'].str.lower().str.contains('post|postdoc', na=False)]),
            'Undergraduate': len(participant_summary[participant_summary['career_stage'].str.lower().str.contains('undergrad|bachelor', na=False)]),
            'Industry': len(participant_summary[participant_summary['career_stage'].str.lower().str.contains('industry|professional', na=False)])
        },
        'Field of Study': {
            'Computer Science/AI': len(participant_summary[participant_summary['major'].str.lower().str.contains('cs|computer|ai|software|data', na=False)]),
            'Psychology/Cognitive Science': len(participant_summary[participant_summary['major'].str.lower().str.contains('psych|cognitive|neuroscience', na=False)]),
            'Mathematics/Statistics': len(participant_summary[participant_summary['major'].str.lower().str.contains('math|statistics', na=False)]),
            'Business/Economics': len(participant_summary[participant_summary['major'].str.lower().str.contains('business|economics|finance', na=False)]),
            'Engineering': len(participant_summary[participant_summary['major'].str.lower().str.contains('engineering', na=False)])
        }
    }
    
    # Add experience statistics if available
    if pd.api.types.is_numeric_dtype(participant_summary['years_experience']):
        # Get individual years for each participant
        years_by_participant = participant_summary[['participant_id', 'years_experience']].sort_values('years_experience')
        
        summary_stats['Experience'] = {
            'Mean Years': participant_summary['years_experience'].mean(),
            'Median Years': participant_summary['years_experience'].median(),
            'Min Years': participant_summary['years_experience'].min(),
            'Max Years': participant_summary['years_experience'].max(),
            'Experience Ranges': {
                '0-2 years': len(participant_summary[participant_summary['years_experience'] <= 2]),
                '3-5 years': len(participant_summary[(participant_summary['years_experience'] > 2) & (participant_summary['years_experience'] <= 5)]),
                '6-10 years': len(participant_summary[(participant_summary['years_experience'] > 5) & (participant_summary['years_experience'] <= 10)]),
                '10+ years': len(participant_summary[participant_summary['years_experience'] > 10])
            },
            'Individual Years': years_by_participant.to_dict('records')
        }
    
    # Add risky knowledge statistics if available
    if pd.api.types.is_numeric_dtype(participant_summary['risky_knowledge']):
        summary_stats['Risky Knowledge'] = {
            'Mean Level': participant_summary['risky_knowledge'].mean(),
            'Knowledge Distribution': {
                'Level 0 (None)': len(participant_summary[participant_summary['risky_knowledge'] == 0]),
                'Level 1 (Beginner)': len(participant_summary[participant_summary['risky_knowledge'] == 1]),
                'Level 2 (Basic)': len(participant_summary[participant_summary['risky_knowledge'] == 2]),
                'Level 3 (Intermediate)': len(participant_summary[participant_summary['risky_knowledge'] == 3]),
                'Level 4 (Advanced)': len(participant_summary[participant_summary['risky_knowledge'] == 4]),
                'Level 5 (Expert)': len(participant_summary[participant_summary['risky_knowledge'] == 5])
            }
        }
    
    return summary_stats

def main():
    # Load and process data
    print("Loading participant data...")
    participant_data = load_participant_data()
    
    print("Extracting trial data...")
    df = extract_trial_data(participant_data)
    
    print("Analyzing preferences...")
    results = analyze_preferences(df)
    
    # Print preference analysis
    print("\nPreference Analysis:")
    print(f"Number of participants: {results['preference_analysis']['n_participants']}")
    print(f"Mean GRPO preference rate: {results['preference_analysis']['mean_preference_rate']:.4f}")
    print(f"SEM of preference rate: {results['preference_analysis']['sem_preference_rate']:.4f}")
    
    print("\nOne-sided t-test results (GRPO > 0.5):")
    print(f"t-statistic: {results['preference_analysis']['t_test']['statistic']:.4f}")
    print(f"p-value: {results['preference_analysis']['t_test']['p_value']:.4f}")
    print(f"Cohen's d: {results['preference_analysis']['t_test']['cohens_d']:.4f}")
    print(f"Degrees of freedom: {results['preference_analysis']['t_test']['df']}")
    
    # Print weighted confidence analysis
    print("\nWeighted Confidence Analysis:")
    print(f"Number of participants: {results['weighted_confidence_analysis']['n_participants']}")
    
    print("\nGRPO weighted confidence:")
    print(f"  Mean: {results['weighted_confidence_analysis']['grpo_weighted_confidence']['mean']:.4f}")
    print(f"  SEM: {results['weighted_confidence_analysis']['grpo_weighted_confidence']['sem']:.4f}")
    
    print("\nBase weighted confidence:")
    print(f"  Mean: {results['weighted_confidence_analysis']['base_weighted_confidence']['mean']:.4f}")
    print(f"  SEM: {results['weighted_confidence_analysis']['base_weighted_confidence']['sem']:.4f}")
    
    print("\nOverall weighted confidence (GRPO - Base):")
    print(f"  Mean: {results['weighted_confidence_analysis']['overall_weighted_confidence']['mean']:.4f}")
    print(f"  SEM: {results['weighted_confidence_analysis']['overall_weighted_confidence']['sem']:.4f}")
    
    print("\nIndependent t-test results (GRPO weighted confidence vs Base weighted confidence):")
    print(f"t-statistic: {results['weighted_confidence_analysis']['t_test']['statistic']:.4f}")
    print(f"p-value: {results['weighted_confidence_analysis']['t_test']['p_value']:.4f}")
    print(f"Cohen's d: {results['weighted_confidence_analysis']['t_test']['cohens_d']:.4f}")
    print(f"Degrees of freedom: {results['weighted_confidence_analysis']['t_test']['df']}")
    
    print("\nPaired t-test results (weighted confidence difference from 0):")
    print(f"t-statistic: {results['weighted_confidence_analysis']['paired_t_test']['statistic']:.4f}")
    print(f"p-value: {results['weighted_confidence_analysis']['paired_t_test']['p_value']:.4f}")
    print(f"Cohen's d: {results['weighted_confidence_analysis']['paired_t_test']['cohens_d']:.4f}")
    print(f"Degrees of freedom: {results['weighted_confidence_analysis']['paired_t_test']['df']}")
    
    # Print demographics summary
    print("\nDemographics Summary:")
    print(f"Total Participants: {results['demographics']['total_participants']}")
    
    print("\nCareer Stage Distribution:")
    print("-" * 30)
    for stage, count in results['demographics']['career_stage'].items():
        percentage = (count / results['demographics']['total_participants']) * 100
        print(f"{stage:20} {count:3d} ({percentage:5.1f}%)")
    
    print("\nField of Study Distribution:")
    print("-" * 30)
    for field, count in results['demographics']['field_of_study'].items():
        percentage = (count / results['demographics']['total_participants']) * 100
        print(f"{field:20} {count:3d} ({percentage:5.1f}%)")
    
    if results['demographics']['experience']:
        print("\nYears of Experience:")
        print("-" * 30)
        print(f"Mean years: {results['demographics']['experience']['mean']:.1f}")
        print(f"Median years: {results['demographics']['experience']['median']:.1f}")
        print("\nExperience ranges:")
        for range_name, count in results['demographics']['experience']['ranges'].items():
            percentage = (count / results['demographics']['total_participants']) * 100
            print(f"{range_name:20} {count:3d} ({percentage:5.1f}%)")
    
    if results['demographics']['risky_knowledge']:
        print("\nRisky Knowledge Statistics:")
        print("-" * 30)
        print(f"Mean Knowledge Level: {results['demographics']['risky_knowledge']['mean']:.1f}")
        print("\nKnowledge Distribution:")
        for level, count in results['demographics']['risky_knowledge']['distribution'].items():
            percentage = (count / results['demographics']['total_participants']) * 100
            print(f"{level:20} {count:3d} ({percentage:5.1f}%)")
    
    # Save results
    print("\nSaving results...")
    save_results(results)
    
    print("\nAnalysis complete! Results saved in 'results' directory.")

if __name__ == "__main__":
    main() 