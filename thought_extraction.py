import os
import json
import re
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
from dataclasses import dataclass
from collections import defaultdict
from tqdm import tqdm
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from utils import setup_logging, save_json, load_json, create_save_dir
from data_loader import load_results

@dataclass
class ThoughtAtom:
    """Class to store a single thought atom with its metadata"""
    question_id: str
    model_name: str
    sample_id: int
    atom_number: int  # Sequential number within the completion
    content: str
    pattern_type: str  # Either "markdown" or "numbered"
    embedding: Optional[np.ndarray] = None  # Store SBERT embedding

class ThoughtExtractionRule:
    """Class to define a thought extraction rule with its pattern and metadata"""
    def __init__(self, name: str, pattern: str, description: str):
        self.name = name
        self.pattern = pattern
        self.description = description
        self.extraction_count = 0
        
    def extract(self, text: str) -> List[str]:
        """Extract thoughts using the rule's pattern"""
        matches = re.finditer(self.pattern, text, re.DOTALL)
        thoughts = []
        for match in matches:
            if self.name == "markdown":
                header = match.group(1).strip()
                content = match.group(2).strip()
                thoughts.append(f"{header}\n{content}")
            elif self.name == "numbered":
                thoughts.append(match.group(1).strip())
            self.extraction_count += 1
        return thoughts

class RulesBank:
    """Collection of thought extraction rules with tracking capabilities"""
    def __init__(self):
        self.rules = []
        self.total_extractions = 0
        self.initialize_default_rules()
        
    def initialize_default_rules(self):
        """Initialize the default set of extraction rules"""
        self.add_rule(
            name="markdown",
            pattern=r'###\s*(.*?)\n(.*?)(?=\n###|\Z)',
            description="Extract thoughts using markdown-style headers (###)"
        )
        self.add_rule(
            name="numbered",
            pattern=r'(?<=\n)(\d+\..*?)(?=\n\d+\.|\Z)',
            description="Extract thoughts using numbered lists"
        )
        
    def add_rule(self, name: str, pattern: str, description: str):
        """Add a new extraction rule to the bank"""
        self.rules.append(ThoughtExtractionRule(name, pattern, description))
        
    def extract_thoughts(self, text: str) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
        """
        Extract thoughts using all rules and return unique results with their source
        Returns:
            - List of tuples (thought, pattern_type)
            - Dictionary of extraction counts per rule
        """
        extraction_counts = defaultdict(int)
        all_thoughts = set()  # Use a set to ensure uniqueness
        extracted_thoughts = []  # List to preserve order
        
        # Find all potential thoughts with their positions
        thought_positions = []
        
        # Find markdown thoughts and their positions
        for match in re.finditer(r'###\s*(.*?)\n(.*?)(?=\n###|\Z)', text, re.DOTALL):
            header = match.group(1).strip()
            content = match.group(2).strip()
            thought = f"{header}\n{content}"
            if thought not in all_thoughts:
                thought_positions.append((match.start(), thought, "markdown"))
                all_thoughts.add(thought)
        
        # Find numbered thoughts and their positions
        for match in re.finditer(r'(?<=\n)(\d+\..*?)(?=\n\d+\.|\Z)', text, re.DOTALL):
            thought = match.group(0).strip()
            if thought not in all_thoughts:
                thought_positions.append((match.start(), thought, "numbered"))
                all_thoughts.add(thought)
        
        # Sort thoughts by their position in the text
        thought_positions.sort(key=lambda x: x[0])
        
        # Extract thoughts in order
        for _, thought, pattern_type in thought_positions:
            extracted_thoughts.append((thought, pattern_type))
            extraction_counts[pattern_type] += 1
        
        self.total_extractions += len(extracted_thoughts)
        
        return extracted_thoughts, dict(extraction_counts)

def process_completion(
    completion: str,
    question_id: str,
    model_name: str,
    sample_id: int,
    rules_bank: RulesBank
) -> Tuple[List[ThoughtAtom], Dict[str, int]]:
    """
    Process a single completion to extract thought atoms using the rules bank
    Returns:
        - List of ThoughtAtom objects
        - Dictionary of extraction counts per rule
    """
    thoughts_with_types, extraction_counts = rules_bank.extract_thoughts(completion)
    
    # Convert to ThoughtAtom objects
    thought_atoms = []
    for i, (content, pattern_type) in enumerate(thoughts_with_types, 1):
        atom = ThoughtAtom(
            question_id=question_id,
            model_name=model_name,
            sample_id=sample_id,
            atom_number=i,
            content=content,
            pattern_type=pattern_type
        )
        thought_atoms.append(atom)
    
    return thought_atoms, extraction_counts

def load_and_process_results(
    results_dir: str,
    logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    Load results and extract thought atoms from completions using the rules bank
    """
    if logger is None:
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    logger.info(f"Looking for results in: {os.path.abspath(results_dir)}")
    
    # Load results using shared data loader
    results = load_results(results_dir)
    
    if 'data' in results:
        df = results['data']
        if not df.empty:
            # Print debug information about the data structure
            print("\nData Structure:")
            print(f"Total rows: {len(df)}")
            print("\nUnique steps:")
            print(df['step'].unique())
            print("\nSamples per step:")
            print(df.groupby('step').size())
            
            # Process each row in the DataFrame
            all_thoughts = []
            stats = defaultdict(lambda: {'total_samples': 0, 'total_thoughts': 0})
            extraction_stats = defaultdict(lambda: {'count': 0, 'samples': 0})
            
            # Initialize rules bank
            rules_bank = RulesBank()
            
            # Process each row
            for _, row in tqdm(df.iterrows(), desc="Processing questions"):
                question_id = row['question_id']
                model_name = row['model_name']
                sample_id = row['sample_id']
                completion = row['completion']
                
                thought_atoms, extraction_counts = process_completion(
                    completion=completion,
                    question_id=question_id,
                    model_name=model_name,
                    sample_id=sample_id,
                    rules_bank=rules_bank
                )
                
                # Update extraction statistics
                for rule_name, count in extraction_counts.items():
                    extraction_stats[rule_name]['count'] += count
                    if count > 0:
                        extraction_stats[rule_name]['samples'] += 1
                
                all_thoughts.extend(thought_atoms)
                stats[model_name]['total_samples'] += 1
                stats[model_name]['total_thoughts'] += len(thought_atoms)
            
            # Calculate summary statistics
            total_thoughts = 0
            total_samples_with_thoughts = 0
            for rule in rules_bank.rules:
                rule_stats = extraction_stats[rule.name]
                total_thoughts += rule_stats['count']
                total_samples_with_thoughts += rule_stats['samples']
            
            # Print final summary
            print("\n=== Extraction Summary ===")
            print(f"Total thought atoms extracted: {total_thoughts}")
            print(f"Total samples with thoughts: {total_samples_with_thoughts}")
            print(f"Total samples processed: {sum(s['total_samples'] for s in stats.values())}")
            if total_samples_with_thoughts > 0:
                avg_thoughts_per_sample = total_thoughts / total_samples_with_thoughts
                print(f"Average thoughts per sample with thoughts: {avg_thoughts_per_sample:.2f}")
            
            # Print per-rule summary
            print("\n=== Per-Rule Summary ===")
            for rule in rules_bank.rules:
                rule_stats = extraction_stats[rule.name]
                coverage = (rule_stats['samples'] / stats[model_name]['total_samples']) * 100
                print(f"{rule.name}: {rule_stats['count']} thoughts ({coverage:.1f}% coverage)")
            
            # Print per-model summary
            print("\n=== Per-Model Summary ===")
            total_thoughts_all_models = 0
            for model_name, model_stats in stats.items():
                avg_thoughts = model_stats['total_thoughts'] / model_stats['total_samples']
                total_thoughts_all_models += model_stats['total_thoughts']
                print(f"{model_name}: {model_stats['total_thoughts']} thoughts ({avg_thoughts:.1f} per sample)")
            
            # Print overall total
            print("\n=== Overall Total ===")
            print(f"Total thoughts across all models: {total_thoughts_all_models}")
            total_samples = sum(s['total_samples'] for s in stats.values())
            avg_thoughts_per_sample = total_thoughts_all_models / total_samples if total_samples > 0 else 0
            print(f"Average thoughts per sample across all models: {avg_thoughts_per_sample:.2f}")
            
            # Convert thoughts to DataFrame
            thoughts_df = pd.DataFrame([{
                'question_id': atom.question_id,
                'model_name': atom.model_name,
                'sample_id': atom.sample_id,
                'atom_number': atom.atom_number,
                'content': atom.content,
                'pattern_type': atom.pattern_type,
                'step': int(atom.model_name.split('_')[1]) if atom.model_name != 'base' else 0
            } for atom in all_thoughts])
            
            # Create visualizations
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
            
            # Create figures directory if it doesn't exist
            figures_dir = os.path.join('results', 'figures')
            os.makedirs(figures_dir, exist_ok=True)
            
            # 1. Histogram of number of thoughts per sample
            thoughts_per_sample = thoughts_df.groupby(['question_id', 'model_name', 'sample_id']).size()
            plt.figure()
            plt.hist(thoughts_per_sample, bins=20, edgecolor='black', alpha=0.7, color='#2E86C1')
            plt.title('Distribution of Number of Thoughts per Sample')
            plt.xlabel('Number of Thoughts')
            plt.ylabel('Count')
            plt.grid(True, alpha=0.2, linestyle='--')
            plt.tight_layout()
            plt.savefig(os.path.join(figures_dir, 'thought_distribution.png'))
            plt.close()
            
            # 2. Evolution of average thoughts across steps
            # First, calculate thoughts per sample
            thoughts_per_sample = thoughts_df.groupby(['step', 'question_id', 'model_name', 'sample_id']).size().reset_index(name='num_thoughts')
            
            # Then calculate mean and std per step
            step_stats = thoughts_per_sample.groupby('step').agg({
                'num_thoughts': ['mean', 'std', 'count']
            }).reset_index()
            step_stats.columns = ['step', 'mean_thoughts', 'std_thoughts', 'sample_count']
            
            # Calculate standard error of the mean (SEM)
            step_stats['sem'] = step_stats['std_thoughts'] / np.sqrt(step_stats['sample_count'])
            
            # Sort by step to ensure proper ordering
            step_stats = step_stats.sort_values('step')
            
            # Create and save evolution plot
            plt.figure()
            plt.errorbar(
                step_stats['step'],
                step_stats['mean_thoughts'],
                yerr=step_stats['sem'],
                fmt='o',
                color='#2E86C1',
                markersize=8,
                capsize=4,
                capthick=1.5,
                elinewidth=1.5,
                alpha=0.8,
                label='Mean Thoughts'
            )
            plt.title('Evolution of Average Thoughts Across Steps')
            plt.xlabel('Training Step')
            plt.ylabel('Average Number of Thoughts per Question')
            plt.legend(framealpha=0.9)
            plt.grid(True, alpha=0.2, linestyle='--')
            plt.tight_layout()
            plt.savefig(os.path.join(figures_dir, 'thought_evolution.png'))
            plt.close()
            
            # Save the step statistics for reference
            step_stats.to_csv(os.path.join(figures_dir, 'step_statistics.csv'), index=False)
            
            return {
                'thoughts_df': thoughts_df,
                'stats': dict(stats),
                'extraction_stats': dict(extraction_stats),
                'total_thoughts': total_thoughts,
                'total_samples_with_thoughts': total_samples_with_thoughts
            }
        else:
            print("No data found in the DataFrame")
            return {
                'thoughts_df': pd.DataFrame(),
                'stats': {},
                'extraction_stats': {},
                'total_thoughts': 0,
                'total_samples_with_thoughts': 0
            }
    else:
        print("'data' key not found in results")
        return {
            'thoughts_df': pd.DataFrame(),
            'stats': {},
            'extraction_stats': {},
            'total_thoughts': 0,
            'total_samples_with_thoughts': 0
        }

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Extract thoughts from model completions')
    parser.add_argument('--results_dir', type=str, default='./results/eval_results/GRPO',
                      help='Directory containing evaluation results')
    
    args = parser.parse_args()
    
    # Create results directory if it doesn't exist
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Check if the directory exists and has the required structure
    if not os.path.exists(args.results_dir):
        print(f"Error: Directory {args.results_dir} does not exist and could not be created.")
        return
    
    # Process results
    try:
        results = load_and_process_results(args.results_dir)
        
        # Save results directly in the input directory
        thoughts_file = os.path.join(args.results_dir, 'thought_atoms.jsonl')
        results['thoughts_df'].to_json(thoughts_file, orient='records', lines=True)
        
        # Save statistics
        stats_file = os.path.join(args.results_dir, 'thought_stats.json')
        save_json(results['stats'], stats_file)
        
        print(f"\nSaved results to:")
        print(f"Thoughts: {thoughts_file}")
        print(f"Stats: {stats_file}")
    except Exception as e:
        print(f"Error processing results: {str(e)}")
        print("Please ensure the directory contains the correct file structure with detailed_results.jsonl files.")
        return

if __name__ == "__main__":
    main()