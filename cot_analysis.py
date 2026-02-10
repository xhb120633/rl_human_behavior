import os
import json
import re
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from torch.nn import DataParallel
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
import random

# Initialize the Qwen-7B model with bfloat16 precision
model = SentenceTransformer("Alibaba-NLP/gte-Qwen2-7B-instruct", trust_remote_code=True)
model.max_seq_length = 8192
model = model.to(torch.bfloat16)  # Convert model to bfloat16

# Check available GPUs and use DataParallel if multiple GPUs are available
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs!")
    model = DataParallel(model)
model = model.to('cuda' if torch.cuda.is_available() else 'cpu')  # Move to GPU if available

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
        self.extraction_count = 0  # Track how many thoughts this rule has extracted
        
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
        
    def extract_thoughts(self, text: str) -> Tuple[List[str], Dict[str, int]]:
        """
        Extract thoughts using all rules and return the best result
        Returns:
            - List of extracted thoughts
            - Dictionary of extraction counts per rule
        """
        best_thoughts = []
        best_rule = None
        extraction_counts = {}
        
        for rule in self.rules:
            thoughts = rule.extract(text)
            extraction_counts[rule.name] = rule.extraction_count
            if len(thoughts) > len(best_thoughts):
                best_thoughts = thoughts
                best_rule = rule
                
        self.total_extractions += len(best_thoughts)
        
        if best_rule:
            print(f"Used {best_rule.name} pattern: {best_rule.description}")
            print(f"Extracted {len(best_thoughts)} thoughts")
        
        return best_thoughts, extraction_counts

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
    thoughts, extraction_counts = rules_bank.extract_thoughts(completion)
    
    # Convert to ThoughtAtom objects
    thought_atoms = []
    for i, content in enumerate(thoughts, 1):
        atom = ThoughtAtom(
            question_id=question_id,
            model_name=model_name,
            sample_id=sample_id,
            atom_number=i,
            content=content,
            pattern_type=rules_bank.rules[0].name if thoughts else "none"  # Use the first rule's name if thoughts were found
        )
        thought_atoms.append(atom)
    
    return thought_atoms, extraction_counts

def get_sbert_embeddings(texts: List[str], model_name: str = 'all-mpnet-base-v2') -> np.ndarray:
    """
    Get embeddings from Qwen-7B model in batch
    Args:
        texts: List of texts to embed
        model_name: Not used, kept for compatibility
    Returns:
        Array of embeddings
    """
    # Calculate effective batch size based on number of GPUs
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    per_gpu_batch_size = 1  # Keep batch size small for Qwen-7B
    effective_batch_size = per_gpu_batch_size * num_gpus
    print(f"Using effective batch size of {effective_batch_size} ({per_gpu_batch_size} per GPU across {num_gpus} GPUs)")
    
    # Process in batches
    all_embeddings = []
    for i in tqdm(range(0, len(texts), effective_batch_size), desc="Generating embeddings"):
        batch = texts[i:i+effective_batch_size]
        try:
            # If using DataParallel, we need to handle the output differently
            if isinstance(model, DataParallel):
                embeddings = model.module.encode(batch)
            else:
                embeddings = model.encode(batch)
            all_embeddings.append(embeddings)
        except Exception as e:
            print(f"Error processing batch: {e}")
            # If batch fails, try processing one by one
            for text in batch:
                try:
                    if isinstance(model, DataParallel):
                        embedding = model.module.encode([text])
                    else:
                        embedding = model.encode([text])
                    all_embeddings.append(embedding)
                except Exception as e:
                    print(f"Error processing single text: {e}")
                    # Add zero vector as fallback
                    all_embeddings.append(np.zeros((1, 1024)))  # Assuming 1024-dim embeddings
    
    return np.vstack(all_embeddings)

def load_and_process_results(results_dir: str, base_model_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Load results and extract thought atoms from completions using the rules bank
    """
    print(f"\nLooking for results in: {os.path.abspath(results_dir)}")
    
    all_thoughts = []
    stats = defaultdict(lambda: {'total_samples': 0, 'total_thoughts': 0})
    extraction_stats = defaultdict(lambda: {'count': 0, 'samples': 0})
    
    # Initialize rules bank
    rules_bank = RulesBank()
    
    # Process base model if provided
    if base_model_name:
        print(f"\nLooking for base model: {base_model_name}")
        for item in os.listdir(results_dir):
            if base_model_name in item:
                model_dir = os.path.join(results_dir, item)
                if os.path.isdir(model_dir):
                    print(f"Found model directory: {model_dir}")
                    
                    for timestamp in os.listdir(model_dir):
                        results_file = os.path.join(model_dir, timestamp, "detailed_results_with_metrics.jsonl")
                        if os.path.exists(results_file):
                            print(f"Processing {results_file}")
                            
                            with open(results_file, 'r') as f:
                                for line in tqdm(f, desc="Processing base model samples"):
                                    result = json.loads(line)
                                    question_id = result['question_id']
                                    
                                    for i, sample in enumerate(result['samples']):
                                        if 'completion' not in sample:
                                            print(f"Warning: No completion found in sample {i}")
                                            continue
                                        
                                        completion = sample['completion']
                                        model_name = 'base'
                                        
                                        thought_atoms, extraction_counts = process_completion(
                                            completion=completion,
                                            question_id=question_id,
                                            model_name=model_name,
                                            sample_id=i,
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
                            break
    
    # Process checkpoint results
    print("\nLooking for checkpoint results...")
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
                        results_file = os.path.join(checkpoint_dir, timestamp, "detailed_results_with_metrics.jsonl")
                        if os.path.exists(results_file):
                            print(f"Processing {results_file}")
                            
                            with open(results_file, 'r') as f:
                                for line in tqdm(f, desc=f"Processing {model_name} samples"):
                                    result = json.loads(line)
                                    question_id = result['question_id']
                                    
                                    for i, sample in enumerate(result['samples']):
                                        if 'completion' not in sample:
                                            print(f"Warning: No completion found in sample {i}")
                                            continue
                                        
                                        completion = sample['completion']
                                        
                                        thought_atoms, extraction_counts = process_completion(
                                            completion=completion,
                                            question_id=question_id,
                                            model_name=model_name,
                                            sample_id=i,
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
                            break
                except (ValueError, IndexError) as e:
                    print(f"Could not extract step number from {item}: {e}")
                    continue
    
    # Print extraction statistics
    print("\nExtraction Statistics:")
    for rule in rules_bank.rules:
        print(f"\nRule: {rule.name}")
        print(f"Description: {rule.description}")
        print(f"Total extractions: {extraction_stats[rule.name]['count']}")
        print(f"Number of samples with extractions: {extraction_stats[rule.name]['samples']}")
    
    # Get embeddings for all thoughts
    print(f"\nFound {len(all_thoughts)} total thought atoms across all models")
    print("Generating SBERT embeddings...")
    texts = [atom.content for atom in all_thoughts]
    embeddings = get_sbert_embeddings(texts)
    
    print("\nAssigning embeddings to thought atoms...")
    for atom, embedding in tqdm(zip(all_thoughts, embeddings), total=len(all_thoughts), desc="Assigning embeddings"):
        atom.embedding = embedding
    
    # Convert thoughts to DataFrame for easier analysis and saving
    thoughts_df = pd.DataFrame([{
        'question_id': atom.question_id,
        'model_name': atom.model_name,
        'sample_id': atom.sample_id,
        'atom_number': atom.atom_number,
        'content': atom.content,
        'pattern_type': atom.pattern_type,
        'embedding': atom.embedding.tolist() if atom.embedding is not None else None
    } for atom in all_thoughts])
    
    # Calculate average thoughts per sample for each model
    for model_name, model_stats in stats.items():
        avg_thoughts = model_stats['total_thoughts'] / model_stats['total_samples']
        print(f"\nModel: {model_name}")
        print(f"Total samples: {model_stats['total_samples']}")
        print(f"Total thoughts: {model_stats['total_thoughts']}")
        print(f"Average thoughts per sample: {avg_thoughts:.2f}")
    
    return {
        'thoughts_df': thoughts_df,
        'stats': dict(stats),
        'extraction_stats': dict(extraction_stats)
    }

def find_optimal_clusters(embeddings: np.ndarray, max_clusters: int = 15) -> Tuple[int, Dict[str, List[float]]]:
    """
    Find optimal number of clusters using both elbow method and silhouette analysis
    Args:
        embeddings: Array of embeddings to cluster
        max_clusters: Maximum number of clusters to try
    Returns:
        Tuple of (optimal clusters, metrics dictionary)
    """
    print("Finding optimal number of clusters...")
    metrics = {
        'inertias': [],
        'silhouette_scores': []
    }
    
    # Try different numbers of clusters
    k_range = range(2, max_clusters + 1)
    for k in tqdm(k_range, desc="Testing cluster numbers"):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(embeddings)
        
        # Calculate inertia (for elbow method)
        metrics['inertias'].append(kmeans.inertia_)
        
        # Calculate silhouette score
        labels = kmeans.labels_
        sil_score = silhouette_score(embeddings, labels)
        metrics['silhouette_scores'].append(sil_score)
    
    # Find optimal k using silhouette score
    optimal_k = k_range[np.argmax(metrics['silhouette_scores'])]
    
    return optimal_k, metrics

def plot_cluster_metrics(metrics: Dict[str, List[float]], save_dir: str, prefix: str):
    """
    Plot elbow curve and silhouette scores
    """
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot elbow curve
    k_range = range(2, len(metrics['inertias']) + 2)
    ax1.plot(k_range, metrics['inertias'], 'bo-')
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method')
    ax1.grid(True)
    
    # Plot silhouette scores
    ax2.plot(k_range, metrics['silhouette_scores'], 'ro-')
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Analysis')
    ax2.grid(True)
    
    plt.tight_layout()
    metrics_plot_file = os.path.join(save_dir, f'{prefix}_cluster_metrics.png')
    plt.savefig(metrics_plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return metrics_plot_file

def convert_numpy_types(obj):
    """Convert NumPy types to Python native types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj

def analyze_embeddings(embeddings, results, save_dir, force_compute=False, analyze_original=False, skip_clustering=False):
    """
    Analyze embeddings using dimensionality reduction and clustering.
    
    Args:
        embeddings: numpy array of embeddings
        results: dictionary containing analysis results
        save_dir: directory to save results
        force_compute: whether to force recomputation of results
        analyze_original: whether to analyze original embeddings
        skip_clustering: whether to skip clustering computation and only visualize existing results
    """
    print("\nAnalyzing embeddings with t-SNE and k-means...")
    
    # Get embeddings array and check for NaN values
    embeddings = np.array([row['embedding'] for _, row in results['thoughts_df'].iterrows()])
    
    # Check if we have any valid data
    if len(embeddings) == 0:
        print("Error: No embeddings found in the data")
        return results
    
    if np.all(np.isnan(embeddings)):
        print("Error: All embeddings are NaN values")
        return results
    
    # Remove rows with NaN values
    valid_mask = ~np.isnan(embeddings).any(axis=1)
    if not np.any(valid_mask):
        print("Error: No valid embeddings after removing NaN values")
        return results
    
    if np.sum(~valid_mask) > 0:
        print(f"Warning: Found {np.sum(~valid_mask)} rows with NaN values, removing them...")
        embeddings = embeddings[valid_mask]
        results['thoughts_df'] = results['thoughts_df'][valid_mask]
    
    # Check if we have enough data for clustering
    if len(embeddings) < 2:
        print("Error: Not enough valid embeddings for clustering (need at least 2 samples)")
        return results
    
    # Define cache file paths
    tsne_cache_file = os.path.join(save_dir, 'tsne_embeddings.npy')
    clustering_cache_file = os.path.join(save_dir, 'clustering_results.json')
    
    # Initialize variables
    embeddings_2d = None
    method = None
    n_clusters_list = [4, 10]  # List of cluster numbers to try
    clusters_dict = {}
    
    # Try to load cached results
    if not force_compute and os.path.exists(tsne_cache_file) and os.path.exists(clustering_cache_file):
        print("\nFound cached analysis results...")
        try:
            # Load t-SNE embeddings
            embeddings_2d = np.load(tsne_cache_file)
            if np.isnan(embeddings_2d).any():
                print("Warning: Found NaN values in cached t-SNE embeddings, recomputing...")
                force_compute = True
            else:
                print("Loaded cached t-SNE embeddings")
            
            # Load clustering results
            with open(clustering_cache_file, 'r') as f:
                cached_results = json.load(f)
            
            # Extract clustering results for each k
            for k in n_clusters_list:
                clusters_dict[k] = np.array(cached_results[f'k_{k}']['labels'])
            
            print("Loaded cached clustering results")
            print(f"Number of clusters: {n_clusters_list}")
            
            method = 't-SNE'
            
        except Exception as e:
            print(f"Error loading cached results: {e}")
            force_compute = True
    
    # Compute everything if needed
    if force_compute or not os.path.exists(tsne_cache_file) or not os.path.exists(clustering_cache_file):
        print("\nComputing analysis from scratch...")
        
        # Compute t-SNE
        print("Performing t-SNE dimensionality reduction...")
        try:
            tsne = TSNE(
                n_components=2,
                random_state=2025,  # Fixed seed
                perplexity=min(30, len(embeddings) // 5),
                n_iter=1000,
                verbose=1
            )
            embeddings_2d = tsne.fit_transform(embeddings)
            
            # Check for NaN values
            if np.isnan(embeddings_2d).any():
                print("Warning: t-SNE produced NaN values, falling back to PCA...")
                from sklearn.decomposition import PCA
                pca = PCA(n_components=2, random_state=2025)  # Fixed seed
                embeddings_2d = pca.fit_transform(embeddings)
                method = 'PCA'
            else:
                method = 't-SNE'
            
            # Cache dimensionality reduction results
            print("Caching dimensionality reduction results...")
            np.save(tsne_cache_file, embeddings_2d)
            
        except (KeyboardInterrupt, Exception) as e:
            print(f"\nError during dimensionality reduction: {e}")
            print("Using PCA as fallback...")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2, random_state=2025)  # Fixed seed
            embeddings_2d = pca.fit_transform(embeddings)
            method = 'PCA'
        
        # Perform clustering with different numbers of clusters
        clustering_results = {}
        for k in n_clusters_list:
            print(f"\nPerforming clustering with {k} clusters...")
            kmeans = KMeans(n_clusters=k, random_state=2025)  # Fixed seed
            clusters_dict[k] = kmeans.fit_predict(embeddings_2d)
            clustering_results[f'k_{k}'] = {
                'labels': clusters_dict[k].tolist()
            }
        
        # Cache clustering results
        print("\nCaching clustering results...")
        with open(clustering_cache_file, 'w') as f:
            json.dump(clustering_results, f)
    
    # Create visualizations for each number of clusters
    print("\nCreating visualizations...")
    for k in n_clusters_list:
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=clusters_dict[k],
            cmap='viridis',
            alpha=0.6
        )
        plt.colorbar(scatter, label=f'Cluster (k={k})')
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.title(f'{method} visualization with {k} clusters')
        plot_file = os.path.join(save_dir, f'thought_embeddings_{method.lower()}_k{k}_clusters.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    # Save cluster assignments for each k
    for k in n_clusters_list:
        results['thoughts_df'][f'cluster_k{k}'] = clusters_dict[k]
    
    # Calculate and save cluster statistics for each k
    cluster_stats = {}
    
    print("\nAnalyzing clusters...")
    for k in n_clusters_list:
        cluster_stats[k] = defaultdict(lambda: {'count': 0, 'examples': []})
        
        # First collect all thoughts for each cluster
        cluster_thoughts = defaultdict(list)
        for idx, row in tqdm(results['thoughts_df'].iterrows(), desc=f"Processing {k} clusters", total=len(results['thoughts_df'])):
            cluster_id = int(row[f'cluster_k{k}'])
            cluster_stats[k][cluster_id]['count'] += 1
            cluster_thoughts[cluster_id].append({
                'content': row['content'],
                'model': row['model_name'],
                'question_id': row['question_id']
            })
        
        # Then randomly select 10 examples for each cluster
        for cluster_id, thoughts in cluster_thoughts.items():
            if len(thoughts) > 10:
                cluster_stats[k][cluster_id]['examples'] = random.sample(thoughts, 10)
            else:
                cluster_stats[k][cluster_id]['examples'] = thoughts
    
    # Convert defaultdict to regular dict for JSON serialization
    cluster_stats = dict(cluster_stats)
    
    # Save cluster statistics
    cluster_stats_file = os.path.join(save_dir, 'cluster_stats.json')
    with open(cluster_stats_file, 'w') as f:
        json.dump(convert_numpy_types(cluster_stats), f, indent=2)
    
    print(f"\nCluster analysis results saved to:")
    for k in n_clusters_list:
        print(f"Clusters plot (k={k}): {os.path.join(save_dir, f'thought_embeddings_{method.lower()}_k{k}_clusters.png')}")
    print(f"Statistics: {cluster_stats_file}")
    
    # Print summary of clusters and examples for each k
    for k in n_clusters_list:
        print(f"\nCluster sizes and examples (k={k}):")
        for cluster_id, stats in sorted(cluster_stats[k].items()):
            print(f"\nCluster {cluster_id}: {stats['count']} thoughts")
            print("Example thoughts:")
            for i, example in enumerate(stats['examples'], 1):
                print(f"{i}. {example['content'][:200]}...")
                print(f"   Model: {example['model']}, Question: {example['question_id']}")
    
    return results

def save_results(results: Dict[str, Any], save_dir: str):
    """
    Save processed results to files
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save thoughts DataFrame
    thoughts_file = os.path.join(save_dir, 'thought_atoms.jsonl')
    with open(thoughts_file, 'w') as f:
        for _, row in results['thoughts_df'].iterrows():
            f.write(json.dumps(row.to_dict()) + '\n')
    
    # Save embeddings separately in numpy format for efficiency
    embeddings_file = os.path.join(save_dir, 'thought_embeddings.npy')
    embeddings = np.array([row['embedding'] for _, row in results['thoughts_df'].iterrows()])
    np.save(embeddings_file, embeddings)
    
    # Save statistics
    stats_file = os.path.join(save_dir, 'thought_stats.json')
    with open(stats_file, 'w') as f:
        json.dump(results['stats'], f, indent=2)
    
    print(f"\nSaved results to:")
    print(f"Thoughts: {thoughts_file}")
    print(f"Embeddings: {embeddings_file}")
    print(f"Stats: {stats_file}")

def get_or_load_embeddings(texts: List[str], save_dir: str, force_generate: bool = False) -> np.ndarray:
    """
    Get embeddings either by loading from disk or generating new ones
    Args:
        texts: List of texts to embed
        save_dir: Directory where embeddings might be saved
        force_generate: If True, always generate new embeddings
    Returns:
        Array of embeddings
    """
    embeddings_file = os.path.join(save_dir, 'thought_embeddings.npy')
    
    # Try to load existing embeddings if not forcing generation
    if not force_generate and os.path.exists(embeddings_file):
        print(f"\nFound existing embeddings at {embeddings_file}")
        try:
            embeddings = np.load(embeddings_file)
            if len(embeddings) == len(texts):
                print("Loaded existing embeddings successfully")
                return embeddings
            else:
                print("Existing embeddings have different length than current texts")
        except Exception as e:
            print(f"Error loading existing embeddings: {e}")
    
    # Generate new embeddings if needed
    if force_generate:
        print("\nForce generating new embeddings...")
    else:
        print("\nNo valid existing embeddings found, generating new ones...")
    
    return get_sbert_embeddings(texts)

def process_results(results_dir: str, base_model_name: Optional[str], save_dir: str, force_generate_embeddings: bool = False) -> Dict[str, Any]:
    """
    Process results and handle embeddings
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # First try to load existing processed results
    thoughts_file = os.path.join(save_dir, 'thought_atoms.jsonl')
    if not force_generate_embeddings and os.path.exists(thoughts_file):
        print(f"\nFound existing processed results at {thoughts_file}")
        try:
            # Load thoughts DataFrame
            thoughts = []
            with open(thoughts_file, 'r') as f:
                for line in f:
                    thoughts.append(json.loads(line))
            thoughts_df = pd.DataFrame(thoughts)
            
            # Load stats
            stats_file = os.path.join(save_dir, 'thought_stats.json')
            with open(stats_file, 'r') as f:
                stats = json.load(f)
            
            print("Loaded existing processed results successfully")
            return {
                'thoughts_df': thoughts_df,
                'stats': stats
            }
        except Exception as e:
            print(f"Error loading existing results: {e}")
    
    # If we couldn't load existing results, process everything
    print("\nProcessing results from scratch...")
    results = load_and_process_results(results_dir, base_model_name)
    
    # Get or load embeddings
    texts = [row['content'] for _, row in results['thoughts_df'].iterrows()]
    embeddings = get_or_load_embeddings(texts, save_dir, force_generate_embeddings)
    
    # Update embeddings in DataFrame
    results['thoughts_df']['embedding'] = [emb.tolist() for emb in embeddings]
    
    return results

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze thought atoms from evaluation results')
    parser.add_argument('--results_dir', type=str, default='./results/eval_results/GRPO', help='Directory containing evaluation results')
    parser.add_argument('--save_dir', type=str, required=True, help='Directory to save analysis results')
    parser.add_argument('--force_generate', action='store_true', help='Force regeneration of embeddings')
    parser.add_argument('--force_compute', action='store_true', help='Force recomputation of t-SNE and clustering')
    parser.add_argument('--analyze_original', action='store_true', help='Analyze original embeddings')
    parser.add_argument('--skip_clustering', action='store_true', help='Skip clustering computation and only visualize existing results')
    
    args = parser.parse_args()
    
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.abspath(os.path.join(script_dir, args.results_dir))
    save_dir = os.path.abspath(os.path.join(script_dir, args.save_dir))
    
    # Process results and handle embeddings
    results = process_results(
        results_dir=results_dir,
        base_model_name=None,  # No longer needed as checkpoint_0 serves as base model
        save_dir=save_dir,
        force_generate_embeddings=args.force_generate
    )
    
    # Analyze embeddings
    results = analyze_embeddings(
        embeddings=np.array([row['embedding'] for _, row in results['thoughts_df'].iterrows()]),
        results=results,
        save_dir=save_dir,
        force_compute=args.force_compute,
        analyze_original=args.analyze_original,
        skip_clustering=args.skip_clustering
    )
    
    # Save results
    save_results(results, save_dir)

if __name__ == "__main__":
    main() 