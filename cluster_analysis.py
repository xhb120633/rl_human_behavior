import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import logging
import umap
import hdbscan
from sklearn.preprocessing import StandardScaler

from utils import setup_logging, save_json, load_json, create_save_dir, set_random_seed

class ClusterAnalyzer:
    """Class to analyze clustering of embeddings"""
    def __init__(
        self,
        data: pd.DataFrame,
        data_type: str = 'completion',
        seed: int = 42,
        pca_dims: int = 50,
        cluster_method: str = 'hdbscan',
        viz_method: str = 'umap'
    ):
        """
        Initialize the cluster analyzer
        Args:
            data: DataFrame containing embeddings
            data_type: Either 'completion' or 'thought'
            seed: Random seed for reproducibility
            pca_dims: Number of dimensions for PCA reduction
            cluster_method: Clustering method ('hdbscan' or 'kmeans')
            viz_method: Visualization method ('umap' or 'tsne')
        """
        self.logger = setup_logging(os.path.join(os.getcwd(), 'logs'), name='cluster_analyzer')
        set_random_seed(seed)
        
        self.data = data
        self.data_type = data_type
        self.pca_dims = pca_dims
        self.cluster_method = cluster_method
        self.viz_method = viz_method
        
        self._initialize()
    
    def _initialize(self) -> None:
        """Initialize the analyzer"""
        try:
            # Check if embeddings exist
            if 'embedding' not in self.data.columns:
                raise ValueError("No embeddings found in the data")
            
        except Exception as e:
            self.logger.error(f"Error initializing analyzer: {str(e)}")
            raise
    
    def find_optimal_clusters(
        self,
        embeddings: np.ndarray,
        max_clusters: int = 15
    ) -> Tuple[int, Dict[str, List[float]]]:
        """
        Find optimal number of clusters using both elbow method and silhouette analysis
        Args:
            embeddings: Array of embeddings to cluster
            max_clusters: Maximum number of clusters to try
        Returns:
            Tuple of (optimal clusters, metrics dictionary)
        """
        self.logger.info("Finding optimal number of clusters...")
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
    
    def plot_cluster_metrics(
        self,
        metrics: Dict[str, List[float]],
        save_dir: str,
        prefix: str
    ) -> str:
        """
        Plot elbow curve and silhouette scores
        Args:
            metrics: Dictionary containing clustering metrics
            save_dir: Directory to save plots
            prefix: Prefix for plot filename
        Returns:
            Path to the saved plot file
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
    
    def perform_pca(self, embeddings: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Perform PCA dimensionality reduction
        Args:
            embeddings: Array of embeddings
        Returns:
            Tuple of (reduced embeddings, explained variance ratio)
        """
        self.logger.info(f"Performing PCA to reduce dimensions to {self.pca_dims}...")
        
        # Standardize the data
        scaler = StandardScaler()
        embeddings_scaled = scaler.fit_transform(embeddings)
        
        # Perform PCA
        pca = PCA(n_components=self.pca_dims, random_state=42)
        reduced_embeddings = pca.fit_transform(embeddings_scaled)
        
        # Calculate explained variance ratio
        explained_variance = np.sum(pca.explained_variance_ratio_)
        self.logger.info(f"Explained variance ratio: {explained_variance:.4f}")
        
        return reduced_embeddings, explained_variance

    def perform_clustering(
        self,
        save_dir: str,
        analyze_original: bool = False,
        skip_clustering: bool = False
    ) -> Dict[str, Any]:
        """
        Perform clustering analysis on embeddings
        Args:
            save_dir: Directory to save results
            analyze_original: Whether to analyze original embeddings
            skip_clustering: Whether to skip clustering computation
        Returns:
            Dictionary containing clustering results
        """
        self.logger.info(f"\nAnalyzing embeddings with {self.viz_method.upper()} and {self.cluster_method.upper()}...")
        
        # Create save directory
        save_dir = create_save_dir(save_dir, prefix=f'{self.data_type}_clustering_')
        
        # Check if we have any valid data
        if len(self.data) == 0:
            self.logger.error("No embeddings found in the data")
            return {}
        
        # Try to load PCA embeddings first
        try:
            pca_df = load_data(self.data_type, os.path.dirname(save_dir), pca_dims=self.pca_dims)
            self.logger.info("Successfully loaded PCA embeddings")
            embeddings = np.array(pca_df['embedding'].tolist())
        except (FileNotFoundError, ValueError) as e:
            self.logger.info(f"Could not load PCA embeddings: {str(e)}")
            self.logger.info("Loading original embeddings and performing PCA...")
            # Extract embeddings from original data
            embeddings = np.array(self.data['embedding'].tolist())
            
            if np.all(np.isnan(embeddings)):
                self.logger.error("All embeddings are NaN values")
                return {}
            
            # Remove rows with NaN values
            valid_mask = ~np.isnan(embeddings).any(axis=1)
            if not np.any(valid_mask):
                self.logger.error("No valid embeddings after removing NaN values")
                return {}
            
            if np.sum(~valid_mask) > 0:
                self.logger.warning(f"Found {np.sum(~valid_mask)} rows with NaN values, removing them...")
                embeddings = embeddings[valid_mask]
            
            # Check if we have enough data for clustering
            if len(embeddings) < 2:
                self.logger.error("Not enough valid embeddings for clustering (need at least 2 samples)")
                return {}
            
            # Perform PCA
            embeddings_pca, explained_variance = self.perform_pca(embeddings)
            
            # Save PCA embeddings
            save_pca_embeddings(self.data, embeddings_pca, self.data_type, os.path.dirname(save_dir), self.pca_dims)
            
            embeddings = embeddings_pca
        
        # Check if we have enough data for clustering
        if len(embeddings) < 2:
            self.logger.error("Not enough valid embeddings for clustering (need at least 2 samples)")
            return {}
        
        # Define cache file paths
        viz_cache_file = os.path.join(save_dir, f'{self.viz_method}_embeddings.npy')
        clustering_cache_file = os.path.join(save_dir, f'{self.cluster_method}_results.json')
        
        # Initialize variables
        embeddings_2d = None
        clusters = None
        
        # Try to load cached results
        if os.path.exists(viz_cache_file) and os.path.exists(clustering_cache_file):
            self.logger.info("\nFound cached analysis results...")
            try:
                # Load visualization embeddings
                embeddings_2d = np.load(viz_cache_file)
                if np.isnan(embeddings_2d).any():
                    self.logger.warning(f"Found NaN values in cached {self.viz_method.upper()} embeddings, recomputing...")
                else:
                    self.logger.info(f"Loaded cached {self.viz_method.upper()} embeddings")
                
                # Load clustering results
                with open(clustering_cache_file, 'r') as f:
                    clusters = np.array(json.load(f)['labels'])
                
                self.logger.info("Loaded cached clustering results")
                
            except Exception as e:
                self.logger.error(f"Error loading cached results: {e}")
        
        # Compute everything if needed
        if embeddings_2d is None or clusters is None:
            self.logger.info("\nComputing analysis from scratch...")
            
            # Perform visualization
            self.logger.info(f"Performing {self.viz_method.upper()} dimensionality reduction...")
            if self.viz_method == 'umap':
                reducer = umap.UMAP(
                    n_components=2,
                    random_state=42,
                    n_neighbors=min(30, len(embeddings) // 5),
                    min_dist=0.1
                )
            else:  # tsne
                reducer = TSNE(
                    n_components=2,
                    random_state=42,
                    perplexity=min(30, len(embeddings) // 5),
                    n_iter=1000
                )
            
            embeddings_2d = reducer.fit_transform(embeddings)
            np.save(viz_cache_file, embeddings_2d)
            
            # Perform clustering
            self.logger.info(f"Performing {self.cluster_method.upper()} clustering...")
            if self.cluster_method == 'hdbscan':
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=5,
                    min_samples=3,
                    metric='euclidean'
                )
                clusters = clusterer.fit_predict(embeddings)
            else:  # kmeans
                # Find optimal number of clusters
                optimal_k, _ = self.find_optimal_clusters(embeddings)
                kmeans = KMeans(n_clusters=optimal_k, random_state=42)
                clusters = kmeans.fit_predict(embeddings)
            
            # Save clustering results
            with open(clustering_cache_file, 'w') as f:
                json.dump({'labels': clusters.tolist()}, f)
        
        # Create visualization
        self.logger.info("\nCreating visualization...")
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=clusters,
            cmap='viridis',
            alpha=0.6
        )
        plt.colorbar(scatter, label='Cluster')
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.title(f'{self.viz_method.upper()} visualization with {self.cluster_method.upper()} clusters')
        
        viz_plot_file = os.path.join(save_dir, f'embeddings_{self.viz_method}_{self.cluster_method}_clusters.png')
        plt.savefig(viz_plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return {
            'embeddings_pca': embeddings,
            'embeddings_2d': embeddings_2d,
            'clusters': clusters,
            'plot_file': viz_plot_file
        }

def load_data(data_type: str, results_dir: str, pca_dims: Optional[int] = None) -> pd.DataFrame:
    """
    Load embeddings based on data type
    Args:
        data_type: Either 'completion' or 'thought'
        results_dir: Directory containing results
        pca_dims: If specified, try to load PCA-reduced embeddings with this many dimensions
    Returns:
        DataFrame containing embeddings
    """
    logger = setup_logging(os.path.join(os.getcwd(), 'logs'), name='data_loader')
    logger.info(f"Loading {data_type} embeddings...")
    
    # Determine which file to load
    if pca_dims is not None:
        embeddings_file = os.path.join(results_dir, f'{data_type}_embeddings_pca_{pca_dims}d.jsonl')
        logger.info(f"Looking for PCA embeddings at: {embeddings_file}")
        if os.path.exists(embeddings_file):
            logger.info(f"Found PCA embeddings file with {pca_dims} dimensions")
        else:
            logger.info(f"No PCA embeddings file found, will load original embeddings")
            embeddings_file = os.path.join(results_dir, f'{data_type}_embeddings.jsonl')
    else:
        embeddings_file = os.path.join(results_dir, f'{data_type}_embeddings.jsonl')
        logger.info(f"Looking for original embeddings at: {embeddings_file}")
    
    if not os.path.exists(embeddings_file):
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")
    
    # Load data
    logger.info(f"Loading embeddings from {embeddings_file}...")
    df = pd.read_json(embeddings_file, lines=True)
    logger.info(f"Loaded {len(df)} embeddings with {len(df.columns)} columns")
    logger.info(f"Columns: {', '.join(df.columns)}")
    
    if 'embedding' not in df.columns:
        logger.error("No 'embedding' column found in the data")
        raise ValueError("No 'embedding' column found in the data")
    
    # Log embedding dimensions
    sample_embedding = df['embedding'].iloc[0]
    logger.info(f"Embedding dimension: {len(sample_embedding)}")
    
    return df

def save_pca_embeddings(df: pd.DataFrame, pca_embeddings: np.ndarray, data_type: str, results_dir: str, pca_dims: int) -> str:
    """
    Save PCA-reduced embeddings in the same format as the original embeddings file
    Args:
        df: Original DataFrame with embeddings
        pca_embeddings: PCA-reduced embeddings
        data_type: Either 'completion' or 'thought'
        results_dir: Directory to save results
        pca_dims: Number of PCA dimensions
    Returns:
        Path to the saved file
    """
    logger = setup_logging(os.path.join(os.getcwd(), 'logs'), name='pca_saver')
    
    # Create a copy of the original DataFrame
    pca_df = df.copy()
    
    # Replace the embeddings with PCA-reduced ones
    pca_df['embedding'] = pca_embeddings.tolist()
    
    # Save to file
    output_file = os.path.join(results_dir, f'{data_type}_embeddings_pca_{pca_dims}d.jsonl')
    logger.info(f"Saving PCA embeddings to {output_file}...")
    
    # Save as JSONL
    pca_df.to_json(output_file, orient='records', lines=True)
    logger.info(f"Saved {len(pca_df)} PCA embeddings")
    
    return output_file

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze clustering of embeddings')
    parser.add_argument('--data_type', type=str, choices=['completion', 'thought'], required=True,
                      help='Type of data to process')
    parser.add_argument('--pca_dims', type=int, default=100,
                      help='Number of dimensions for PCA reduction')
    parser.add_argument('--cluster_method', type=str, choices=['hdbscan', 'kmeans'], default='hdbscan',
                      help='Clustering method to use')
    parser.add_argument('--viz_method', type=str, choices=['umap', 'tsne'], default='umap',
                      help='Visualization method to use')
    
    args = parser.parse_args()
    
    # Set up logging
    logger = setup_logging(os.path.join(os.getcwd(), 'logs'), name='cluster_analysis')
    logger.info("Starting cluster analysis...")
    logger.info(f"Data type: {args.data_type}")
    logger.info(f"PCA dimensions: {args.pca_dims}")
    logger.info(f"Clustering method: {args.cluster_method}")
    logger.info(f"Visualization method: {args.viz_method}")
    
    # Set up directories
    results_dir = os.path.join(os.getcwd(), 'results', 'eval_results', 'GRPO')
    figures_dir = os.path.join(os.getcwd(), 'results', 'figures')
    
    logger.info(f"Results directory: {results_dir}")
    logger.info(f"Figures directory: {figures_dir}")
    
    # Create directories if they don't exist
    os.makedirs(figures_dir, exist_ok=True)
    logger.info("Created figures directory")
    
    try:
        # Load data
        logger.info("Loading embeddings data...")
        embeddings_df = load_data(args.data_type, results_dir, pca_dims=args.pca_dims)
        
        # Initialize analyzer and run analysis
        logger.info("Initializing cluster analyzer...")
        analyzer = ClusterAnalyzer(
            data=embeddings_df,
            data_type=args.data_type,
            pca_dims=args.pca_dims,
            cluster_method=args.cluster_method,
            viz_method=args.viz_method
        )
        
        # Run clustering analysis
        logger.info("Starting clustering analysis...")
        results = analyzer.perform_clustering(
            save_dir=figures_dir
        )
        
        logger.info(f"Analysis complete. Results saved to {figures_dir}")
        logger.info(f"Plot file: {results['plot_file']}")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {str(e)}")
        return 1
    except Exception as e:
        logger.error(f"Error during analysis: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 