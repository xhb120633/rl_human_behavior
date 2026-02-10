import json
import matplotlib.pyplot as plt
from collections import Counter
import os
from typing import List, Dict, Set, Any
import argparse
import numpy as np
from matplotlib.colors import ListedColormap
import matplotlib.cm as cm
import re
import seaborn as sns

def load_thought_atoms(file_path: str) -> List[Dict]:
    """
    Load thought atoms from a JSONL file.
    
    Args:
        file_path: Path to the thought_atoms.jsonl file
        
    Returns:
        List of thought atom dictionaries
    """
    thought_atoms = []
    with open(file_path, 'r') as f:
        for line in f:
            thought_atoms.append(json.loads(line))
    return thought_atoms

def get_unique_bias_terms(thought_atoms: List[Dict]) -> Set[str]:
    """
    Extract all unique bias terms from thought atoms.
    
    Args:
        thought_atoms: List of thought atom dictionaries
        
    Returns:
        Set of unique bias terms
    """
    unique_terms = set()
    for thought in thought_atoms:
        if 'bias_summary' in thought:
            unique_terms.update(thought['bias_summary'])
    return unique_terms

def extract_checkpoint_step(model_name: str) -> int:
    """
    Extract checkpoint step from model_name.
    
    Args:
        model_name: String in format "checkpoint_X"
        
    Returns:
        Integer checkpoint step
    """
    match = re.search(r'checkpoint_(\d+)', model_name)
    if match:
        return int(match.group(1))
    return -1

def calculate_bias_proportions(thought_atoms: List[Dict], unique_terms: Set[str]) -> Dict[str, Dict[str, float]]:
    """
    Calculate the proportion of each bias term at each checkpoint step.
    Creates a count table for each step and normalizes each row to sum to 1.
    
    Args:
        thought_atoms: List of thought atom dictionaries
        unique_terms: Set of all unique bias terms
        
    Returns:
        Dictionary mapping checkpoint steps to dictionaries of term proportions
    """
    # Group thought atoms by checkpoint step
    checkpoint_groups = {}
    for thought in thought_atoms:
        if 'bias_summary' in thought and 'model_name' in thought:
            checkpoint = extract_checkpoint_step(thought['model_name'])
            if checkpoint >= 0:  # Only include valid checkpoint steps
                if checkpoint not in checkpoint_groups:
                    checkpoint_groups[checkpoint] = []
                checkpoint_groups[checkpoint].append(thought)
    
    # Calculate proportions for each checkpoint
    proportions = {}
    for checkpoint, thoughts in checkpoint_groups.items():
        # Count occurrences of each term
        term_counts = Counter()
        for thought in thoughts:
            if 'bias_summary' in thought:
                term_counts.update(thought['bias_summary'])
        
        # Calculate total count for this checkpoint
        total_count = sum(term_counts.values())
        
        # Calculate proportions
        checkpoint_proportions = {}
        for term in unique_terms:
            checkpoint_proportions[term] = term_counts[term] / total_count if total_count > 0 else 0
        
        # Verify proportions sum to 1
        prop_sum = sum(checkpoint_proportions.values())
        if abs(prop_sum - 1.0) > 1e-10:  # Allow for small floating point errors
            print(f"Warning: Proportions for checkpoint {checkpoint} sum to {prop_sum}")
        
        proportions[checkpoint] = checkpoint_proportions
    
    return proportions

def plot_bias_evolution(proportions: Dict[str, Dict[str, float]], output_path: str) -> None:
    """
    Create a stacked area plot showing the evolution of bias term proportions.
    
    Args:
        proportions: Dictionary of checkpoint proportions
        output_path: Path to save the plot
    """
    # Get checkpoint steps
    checkpoints = sorted(proportions.keys())
    
    if not checkpoints:
        print("Warning: No valid checkpoint steps found in the data")
        return
    
    # Get all unique terms
    terms = list(next(iter(proportions.values())).keys())
    
    # Prepare data for plotting
    data = np.zeros((len(checkpoints), len(terms)))
    for i, checkpoint in enumerate(checkpoints):
        for j, term in enumerate(terms):
            data[i, j] = proportions[checkpoint][term]
    
    # Print data for verification
    print("\nData verification:")
    for i, checkpoint in enumerate(checkpoints):
        row_sum = np.sum(data[i])
        print(f"Checkpoint {checkpoint}: sum = {row_sum:.6f}")
        if abs(row_sum - 1.0) > 1e-10:
            print(f"  Warning: Row sum is not 1.0")
    
    # Sort terms by their mean proportion (across all checkpoints) in descending order
    # This will put the most frequent terms at the bottom of the stack
    mean_proportions = np.mean(data, axis=0)
    sort_idx = np.argsort(-mean_proportions)  # Note the negative sign for descending order
    terms = [terms[i] for i in sort_idx]
    data = data[:, sort_idx]
    
    # Create the plot
    plt.figure(figsize=(15, 8))
    
    # Create a colormap with enough distinct colors
    cmap = plt.cm.get_cmap('tab20', len(terms))
    colors = [cmap(i) for i in range(len(terms))]
    
    # Create stacked area plot
    plt.stackplot(checkpoints, data.T, labels=terms, colors=colors)
    
    # Customize the plot
    plt.xlabel('Checkpoint Step')
    plt.ylabel('Proportion')
    plt.title('Evolution of Bias Terms Across Training')
    
    # Add legend outside the plot
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
    # Adjust layout to make room for the legend
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

def plot_bias_counts(thought_atoms: List[Dict], output_path: str) -> None:
    """
    Create a bar plot of bias term counts.
    
    Args:
        thought_atoms: List of thought atom dictionaries
        output_path: Path to save the plot
    """
    # Count frequency of each bias term
    bias_counts = Counter()
    for thought in thought_atoms:
        if 'bias_summary' in thought:
            bias_counts.update(thought['bias_summary'])
    
    # Sort terms by count
    terms, counts = zip(*sorted(bias_counts.items(), key=lambda x: x[1], reverse=True))
    
    # Create bar plot
    plt.figure(figsize=(12, 6))
    bars = plt.bar(terms, counts)
    
    # Add count labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')
    
    # Customize plot
    plt.xlabel('Bias Terms')
    plt.ylabel('Count')
    plt.title('Frequency of Bias Terms')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

def build_bias_giant_df(thought_atoms: List[Dict]) -> 'pd.DataFrame':
    """
    Build a long-form DataFrame with columns: checkpoint, bias, count, proportion.
    Similar to the pipeline used in thought-analysis.ipynb.
    """
    import pandas as pd
    # Collect per-checkpoint counts
    records = []
    # Determine all unique checkpoints present
    steps_present = sorted({
        int(th.get('model_name', '').split('_')[1])
        for th in thought_atoms
        if 'model_name' in th and th.get('model_name', '').startswith('checkpoint_')
    })
    for checkpoint in steps_present:
        # Filter thoughts for this checkpoint
        step_thoughts = [th for th in thought_atoms
                         if th.get('model_name') == f'checkpoint_{checkpoint}']
        # Count terms
        term_counts = Counter()
        for th in step_thoughts:
            if 'bias_summary' in th and isinstance(th['bias_summary'], list):
                term_counts.update(th['bias_summary'])
        total = sum(term_counts.values())
        if total == 0:
            continue
        for term, c in term_counts.items():
            records.append({
                'checkpoint': float(checkpoint),
                'bias': term,
                'count': int(c),
                'proportion': c / total
            })
    return pd.DataFrame(records)

def plot_bias_time_series(giant_df: 'pd.DataFrame',
                          output_path: str,
                          total_epochs: int = 3,
                          top_k: int = 8,
                          selection: str = "last",
                          include_complexity_cluster: bool = True,
                          label_jitter: bool = True) -> None:
    """
    Create a line plot showing the evolution of top-K bias term proportions over training.
    X-axis is normalized to epochs [0, total_epochs] based on max checkpoint.
    selection: "last" (default), "first", or "sum" for across-all-blocks.
    include_complexity_cluster: if True, also plot the aggregated "Complexity Aversion" line.
    label_jitter: if True, apply slight vertical jitter to text labels to reduce overlaps.
    """
    if giant_df.empty:
        print("Warning: No bias data available to plot time series.")
        return
    selection = selection.lower().strip()
    if selection == "last":
        # Pick top biases from the LAST checkpoint by proportion
        last_cp = float(giant_df['checkpoint'].max())
        base_df = giant_df[giant_df['checkpoint'] == last_cp]
        top_biases = (base_df.sort_values('proportion', ascending=False)
                            .head(top_k)['bias'].tolist())
    elif selection == "first":
        # Pick top biases from the FIRST checkpoint by proportion
        first_cp = float(giant_df['checkpoint'].min())
        base_df = giant_df[giant_df['checkpoint'] == first_cp]
        top_biases = (base_df.sort_values('proportion', ascending=False)
                            .head(top_k)['bias'].tolist())
    elif selection == "sum":
        # Pick top biases across all checkpoints by summed proportion
        top_biases = (giant_df.groupby('bias')['proportion']
                      .sum()
                      .sort_values(ascending=False)
                      .head(top_k)
                      .index.tolist())
    else:
        print(f"Unknown selection '{selection}', defaulting to 'last'.")
        last_cp = float(giant_df['checkpoint'].max())
        base_df = giant_df[giant_df['checkpoint'] == last_cp]
        top_biases = (base_df.sort_values('proportion', ascending=False)
                            .head(top_k)['bias'].tolist())
    import pandas as pd
    cluster_df = None
    plot_biases = list(top_biases)
    if include_complexity_cluster:
        # Build a Complexity Aversion (cluster) line from terms containing 'complex' or 'simp' (exclude 'simpson')
        cluster_rows = []
        for cp, df_cp in giant_df.groupby('checkpoint'):
            mask = df_cp['bias'].str.lower().str.contains(r'(complex|simp)')
            mask = mask & (~df_cp['bias'].str.lower().str.contains('simpson'))
            sub = df_cp[mask]
            prop_sum = float(sub['proportion'].sum()) if not sub.empty else 0.0
            count_sum = int(sub['count'].sum()) if 'count' in sub.columns and not sub.empty else 0
            cluster_rows.append({'checkpoint': float(cp), 'bias': 'Complexity Aversion',
                                 'count': count_sum, 'proportion': prop_sum})
        cluster_df = pd.DataFrame(cluster_rows).sort_values('checkpoint')
        if not cluster_df.empty:
            plot_biases = list(dict.fromkeys(top_biases + ['Complexity Aversion']))
    plot_df = giant_df[giant_df['bias'].isin(top_biases)].copy()
    # Determine max step across plotted data for epoch normalization
    max_candidates = []
    if not plot_df.empty:
        max_candidates.append(float(plot_df['checkpoint'].max()))
    if include_complexity_cluster and cluster_df is not None and not cluster_df.empty:
        max_candidates.append(float(cluster_df['checkpoint'].max()))
    max_step = max(max_candidates) if max_candidates else 0.0
    # Normalize steps to epochs
    plot_df['epoch'] = plot_df['checkpoint'] * (total_epochs / max_step) if max_step > 0 else plot_df['checkpoint']
    # Plot
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 3.5))
    colors = sns.color_palette("Set2", n_colors=len(plot_biases))
    for i, bias in enumerate(plot_biases):
        if include_complexity_cluster and bias == 'Complexity Aversion':
            bdf = cluster_df.copy()
            bdf['epoch'] = bdf['checkpoint'] * (total_epochs / max_step) if max_step > 0 else bdf['checkpoint']
            bdf = bdf.sort_values('epoch')
        else:
            bdf = plot_df[plot_df['bias'] == bias].sort_values('epoch')
        plt.plot(bdf['epoch'], bdf['proportion'],
                 label=bias, color=colors[i], alpha=0.9, linewidth=2 if bias == 'Complexity Aversion' else 1.5,
                 linestyle='-' if bias == 'Complexity Aversion' else '-')
    # Expand x-limit slightly to leave room for end labels
    plt.xlim([0, total_epochs * 1.05])
    # Add end-of-line labels for readability
    for i, bias in enumerate(plot_biases):
        if include_complexity_cluster and bias == 'Complexity Aversion':
            bdf = cluster_df.copy()
            bdf['epoch'] = bdf['checkpoint'] * (total_epochs / max_step) if max_step > 0 else bdf['checkpoint']
            bdf = bdf.sort_values('epoch')
        else:
            bdf = plot_df[plot_df['bias'] == bias].sort_values('epoch')
        if not bdf.empty:
            x_last = float(bdf['epoch'].iloc[-1])
            y_last = float(bdf['proportion'].iloc[-1])
            jitter = (i - len(plot_biases) / 2) * 0.01 if label_jitter else 0.0
            plt.text(x_last, y_last + jitter, bias,
                     color=colors[i], fontsize=9, ha='left', va='center',
                     clip_on=False)
    plt.xlabel('Epoch')
    plt.ylabel('Proportion of Cognitive Mechanisms')
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

def validate_bias_terms(thought_atoms: List[Dict], results_dir: str) -> Dict[str, Any]:
    """
    Validate that all bias terms in processed data match the original thought atoms.
    
    Args:
        thought_atoms: Processed thought atoms
        results_dir: Directory containing the original thought_atoms.jsonl
        
    Returns:
        Dictionary containing validation results
    """
    # Count bias terms in processed data
    processed_counter = Counter()
    processed_thoughts = 0
    for thought in thought_atoms:
        if 'bias_summary' in thought:
            processed_counter.update(thought['bias_summary'])
            processed_thoughts += 1
    
    # Load and count bias terms in original data
    original_file = os.path.join(results_dir, 'thought_atoms.jsonl')
    if not os.path.exists(original_file):
        print(f"Error: Could not find original thought_atoms.jsonl at {original_file}")
        return None
    
    original_counter = Counter()
    original_thoughts = 0
    with open(original_file, 'r') as f:
        for line in f:
            thought = json.loads(line)
            if 'bias_summary' in thought:
                original_counter.update(thought['bias_summary'])
                original_thoughts += 1
    
    # Compare counts
    validation_results = {
        "processed": {
            "total_thoughts": processed_thoughts,
            "total_terms": sum(processed_counter.values()),
            "unique_terms": len(processed_counter),
            "term_counts": dict(processed_counter)
        },
        "original": {
            "total_thoughts": original_thoughts,
            "total_terms": sum(original_counter.values()),
            "unique_terms": len(original_counter),
            "term_counts": dict(original_counter)
        },
        "differences": {
            "missing_in_processed": [],
            "extra_in_processed": [],
            "count_mismatches": []
        }
    }
    
    # Find differences
    for term, orig_count in original_counter.items():
        proc_count = processed_counter.get(term, 0)
        if proc_count == 0:
            validation_results["differences"]["missing_in_processed"].append(term)
        elif proc_count != orig_count:
            validation_results["differences"]["count_mismatches"].append({
                "term": term,
                "original_count": orig_count,
                "processed_count": proc_count
            })
    
    for term in processed_counter:
        if term not in original_counter:
            validation_results["differences"]["extra_in_processed"].append(term)
    
    # Print validation results
    print("\nBias Term Validation Results:")
    print(f"Processed data: {processed_thoughts} thoughts, {sum(processed_counter.values())} total terms, {len(processed_counter)} unique terms")
    print(f"Original data: {original_thoughts} thoughts, {sum(original_counter.values())} total terms, {len(original_counter)} unique terms")
    
    if validation_results["differences"]["missing_in_processed"]:
        print(f"\nTerms missing in processed data ({len(validation_results['differences']['missing_in_processed'])}):")
        for term in validation_results["differences"]["missing_in_processed"]:
            print(f"- {term}")
    
    if validation_results["differences"]["extra_in_processed"]:
        print(f"\nExtra terms in processed data ({len(validation_results['differences']['extra_in_processed'])}):")
        for term in validation_results["differences"]["extra_in_processed"]:
            print(f"- {term}")
    
    if validation_results["differences"]["count_mismatches"]:
        print(f"\nTerms with count mismatches ({len(validation_results['differences']['count_mismatches'])}):")
        for mismatch in validation_results["differences"]["count_mismatches"]:
            print(f"- {mismatch['term']}: original={mismatch['original_count']}, processed={mismatch['processed_count']}")
    
    return validation_results

def plot_complexity_rank_time_series(giant_df: 'pd.DataFrame',
                                     output_path: str,
                                     total_epochs: int = 3) -> None:
    """
    Plot relative rank over time for bias terms containing 'complex' or 'simp'
    (case-insensitive) using the same time-series style. Rank 1 is top.
    """
    if giant_df.empty:
        print("Warning: No bias data available to plot rank time series.")
        return
    import pandas as pd
    # Filter complexity terms (exclude simpson)
    comp_mask = giant_df['bias'].apply(lambda x: isinstance(x, str) and
                                       (('complex' in x.lower()) or ('simp' in x.lower())) and
                                       ('simpson' not in x.lower()))
    comp_df = giant_df[comp_mask].copy()
    if comp_df.empty:
        print("Warning: No bias terms matching 'complex' or 'simp' found.")
        return
    # Build filled proportion tables across all checkpoints
    checkpoints = sorted(set(float(c) for c in giant_df['checkpoint'].tolist()))
    max_cp = max(checkpoints) if checkpoints else 0.0
    epochs = [cp * (total_epochs / max_cp) if max_cp > 0 else cp for cp in checkpoints]
    # Full table for ALL biases (to compute ranks among all)
    all_terms = sorted(giant_df['bias'].unique().tolist())
    full_prop_table = pd.DataFrame(0.0, index=epochs, columns=all_terms)
    for term in all_terms:
        tsub = giant_df[giant_df['bias'] == term][['checkpoint', 'proportion']]
        tmap = {float(r['checkpoint']): float(r['proportion']) for _, r in tsub.iterrows()}
        for cp, ep in zip(checkpoints, epochs):
            full_prop_table.at[ep, term] = float(tmap.get(cp, 0.0))
    rank_table_all = full_prop_table.rank(axis=1, method='min', ascending=False)
    # Extract only complexity terms for plotting (but ranks are among all terms)
    terms = sorted(comp_df['bias'].unique().tolist())
    # Plot
    import matplotlib.pyplot as plt
    unique_biases = terms
    colors = sns.color_palette("Set2", n_colors=len(unique_biases))
    plt.figure(figsize=(7, 3.5))
    for i, term in enumerate(unique_biases):
        plt.plot(full_prop_table.index, rank_table_all[term].values, color=colors[i], alpha=0.9)
    # Labels at end near the last point
    epoch_max = float(total_epochs)
    x_margin = 0.08 * epoch_max
    # Determine top-3 by best (lowest) final rank
    finals_rank = [(term, float(rank_table_all[term].values[-1])) for term in unique_biases]
    finals_rank.sort(key=lambda x: x[1])  # ascending rank (1 is best)
    top3 = {t for t, _ in finals_rank[:3]}
    other_rank_values = []
    for i, term in enumerate(unique_biases):
        y_last = float(rank_table_all[term].values[-1])
        x_label = epoch_max + (x_margin * 0.3)
        if term in top3:
            plt.text(x_label, y_last, term, color=colors[i], fontsize=9, ha='left', va='center', clip_on=False)
        else:
            other_rank_values.append(y_last)
    if other_rank_values:
        avg_rank = float(np.mean(other_rank_values))
        x_label = epoch_max + (x_margin * 0.3)
        plt.text(x_label, avg_rank, "Other complexity-\nrelated terms",
                 color="#666666", fontsize=9, ha='left', va='center', clip_on=False)
    # Invert Y so rank 1 is at top
    ax = plt.gca()
    ax.invert_yaxis()
    # Dynamic Y range based on ranks of complexity terms
    all_ranks_mat = rank_table_all[unique_biases].values
    r_min = float(np.nanmin(all_ranks_mat)) if all_ranks_mat.size else 1.0
    r_max = float(np.nanmax(all_ranks_mat)) if all_ranks_mat.size else 1.0
    pad = max(1.0, 0.1 * (r_max - r_min + 1.0))
    plt.ylim(r_max + pad, max(0.5, r_min - pad))
    plt.xlim([0, epoch_max + x_margin])
    plt.xlabel('Epoch')
    plt.ylabel('Relative Rank (1 = highest)')
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

def _generate_topk_for_dir(results_dir: str,
                           figures_dir: str,
                           total_epochs: int,
                           top_k: int,
                           tag: str,
                           exact_label_y: bool = False) -> None:
    """
    Load bias summaries from a results directory and emit three top-K
    time-series plots (sum/first/last). Does not include complexity cluster.
    """
    try:
        import pandas as pd  # local import
        thought_atoms_path = os.path.join(results_dir, 'thought_atoms.jsonl')
        if not os.path.exists(thought_atoms_path):
            print(f"Skip {tag}: cannot find {thought_atoms_path}")
            return
        atoms = load_thought_atoms(thought_atoms_path)
        gdf = build_bias_giant_df(atoms)
        if gdf.empty:
            print(f"Skip {tag}: no bias data found.")
            return
        # Ensure figures dir exists
        os.makedirs(figures_dir, exist_ok=True)
        out_sum = os.path.join(figures_dir, f'bias_time_series_topk_sum_{tag}.png')
        plot_bias_time_series(gdf, out_sum, total_epochs=total_epochs, top_k=top_k, selection="sum",
                              include_complexity_cluster=False, label_jitter=not exact_label_y)
        print(f"{tag}: top-K time series (sum) saved to {out_sum}")
        out_first = os.path.join(figures_dir, f'bias_time_series_topk_first_{tag}.png')
        plot_bias_time_series(gdf, out_first, total_epochs=total_epochs, top_k=top_k, selection="first",
                              include_complexity_cluster=False, label_jitter=not exact_label_y)
        print(f"{tag}: top-K time series (first) saved to {out_first}")
        out_last = os.path.join(figures_dir, f'bias_time_series_topk_last_{tag}.png')
        plot_bias_time_series(gdf, out_last, total_epochs=total_epochs, top_k=top_k, selection="last",
                              include_complexity_cluster=False, label_jitter=not exact_label_y)
        print(f"{tag}: top-K time series (last) saved to {out_last}")
    except Exception as e:
        print(f"Warning: failed to generate top-K plots for {tag}: {e}")

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Analyze bias summaries from thought atoms')
    parser.add_argument('--results_dir', default='./results/eval_results/complexity_aversion',
                      help='Directory containing thought_atoms.jsonl')
    parser.add_argument('--total_epochs', type=int, default=3,
                      help='Total epochs for x-axis normalization on time series plot')
    parser.add_argument('--top_k', type=int, default=8,
                      help='Top-K biases to show in time series')
    args = parser.parse_args()
    
    # Construct path to thought atoms file
    thought_atoms_path = os.path.join(args.results_dir, 'thought_atoms.jsonl')
    
    # Check if file exists
    if not os.path.exists(thought_atoms_path):
        print(f"Error: Could not find thought_atoms.jsonl at {thought_atoms_path}")
        return
    
    # Load thought atoms
    thought_atoms = load_thought_atoms(thought_atoms_path)
    
    # Validate bias terms
    validation_results = validate_bias_terms(thought_atoms, args.results_dir)
    
    # Get unique bias terms
    unique_terms = get_unique_bias_terms(thought_atoms)
    print(f"Found {len(unique_terms)} unique bias terms:")
    
    # Count frequency of each bias term
    bias_counts = Counter()
    for thought in thought_atoms:
        if 'bias_summary' in thought:
            bias_counts.update(thought['bias_summary'])
    
    # Print counts for each term
    print("\nBias Term Counts:")
    for term, count in sorted(bias_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"- {term}: {count}")
    
    # Create figures directory
    figures_dir = './results/figures'
    os.makedirs(figures_dir, exist_ok=True)
    
    # Build giant_df (checkpoint-bias-proportion table) and plot time series
    try:
        import pandas as pd  # local import to avoid hard dependency earlier
        giant_df = build_bias_giant_df(thought_atoms)
        # Three variants: sum-based, first checkpoint, last checkpoint
        time_series_sum = os.path.join(figures_dir, 'bias_time_series_topk_sum.png')
        plot_bias_time_series(giant_df, time_series_sum, total_epochs=args.total_epochs, top_k=args.top_k, selection="sum")
        print(f"Bias time series (sum) saved to {time_series_sum}")
        time_series_first = os.path.join(figures_dir, 'bias_time_series_topk_first.png')
        plot_bias_time_series(giant_df, time_series_first, total_epochs=args.total_epochs, top_k=args.top_k, selection="first")
        print(f"Bias time series (first) saved to {time_series_first}")
        time_series_last = os.path.join(figures_dir, 'bias_time_series_topk_last.png')
        plot_bias_time_series(giant_df, time_series_last, total_epochs=args.total_epochs, top_k=args.top_k, selection="last")
        print(f"Bias time series (last) saved to {time_series_last}")
        # Save complexity aversion term list
        terms = sorted({
            b for b in giant_df['bias'].unique().tolist()
            if (('complex' in b.lower()) or ('simp' in b.lower())) and ('simpson' not in b.lower())
        })
        terms_txt = os.path.join(figures_dir, 'complexity_aversion_terms.txt')
        with open(terms_txt, 'w', encoding='utf-8') as f:
            for t in terms:
                f.write(t + '\n')
        print(f"Complexity aversion terms saved to {terms_txt}")
        # Proportion time series for complexity terms only
        try:
            import pandas as pd
            # Build filled time series for complexity terms (zero-filled across epochs)
            comp_df_raw = giant_df[giant_df['bias'].apply(lambda x: isinstance(x, str) and
                                                           (('complex' in x.lower()) or ('simp' in x.lower())) and
                                                           ('simpson' not in x.lower()))].copy()
            if not comp_df_raw.empty:
                checkpoints = sorted(set(float(c) for c in giant_df['checkpoint'].tolist()))
                max_cp = max(checkpoints) if checkpoints else 0.0
                epochs = [cp * (args.total_epochs / max_cp) if max_cp > 0 else cp for cp in checkpoints]
                uniq_terms = sorted(comp_df_raw['bias'].unique().tolist())
                # Build proportion table (rows: epochs, cols: terms), zero-filled
                prop_tbl = pd.DataFrame(0.0, index=epochs, columns=uniq_terms)
                for term in uniq_terms:
                    tsub = comp_df_raw[comp_df_raw['bias'] == term][['checkpoint', 'proportion']]
                    tmap = {float(r['checkpoint']): float(r['proportion']) for _, r in tsub.iterrows()}
                    for cp, ep in zip(checkpoints, epochs):
                        prop_tbl.at[ep, term] = float(tmap.get(cp, 0.0))
                # Plot complexity single-term proportion series (with right-side label margin)
                plt.figure(figsize=(7, 3.5))
                colors = sns.color_palette("Set2", n_colors=len(uniq_terms))
                y_top = float(prop_tbl.values.max()) * 1.1 if prop_tbl.values.size and prop_tbl.values.max() > 0 else 1.0
                x_margin = 0.08 * float(args.total_epochs)
                # Determine top-3 by final value (last non-zero; fallback to last)
                def final_value(series_vals, idx_list):
                    if idx_list.size > 0:
                        return float(series_vals[idx_list[-1]])
                    return float(series_vals[-1])
                finals = []
                for term in uniq_terms:
                    vals = prop_tbl[term].values
                    nz_idx = np.where(vals > 0)[0]
                    finals.append((term, final_value(vals, nz_idx)))
                finals.sort(key=lambda x: x[1], reverse=True)
                top3 = {t for t, _ in finals[:3]}
                # Plot all lines
                for i, term in enumerate(uniq_terms):
                    plt.plot(prop_tbl.index, prop_tbl[term].values, color=colors[i], alpha=0.9)
                # Label top-3 individually; aggregate the rest
                other_y = []
                for i, term in enumerate(uniq_terms):
                    vals = prop_tbl[term].values
                    nz_idx = np.where(vals > 0)[0]
                    if nz_idx.size > 0:
                        idx = int(nz_idx[-1])
                    else:
                        idx = len(vals) - 1
                    y_last = float(vals[idx])
                    if term in top3:
                        x_label = float(args.total_epochs) + (x_margin * 0.3)
                        plt.text(x_label, y_last, term, color=colors[i], fontsize=9, ha='left', va='center', clip_on=False)
                    else:
                        other_y.append(y_last)
                if other_y:
                    avg_y = float(np.mean(other_y))
                    x_label = float(args.total_epochs) + (x_margin * 0.3)
                    plt.text(x_label, avg_y + 0.0003, "Other complexity-\nrelated terms",
                             color="#666666", fontsize=9, ha='left', va='center', clip_on=False)
                plt.ylim(0.0, y_top)
                plt.xlim([0, float(args.total_epochs) + x_margin])
                plt.xlabel('Epoch')
                plt.ylabel('Proportion')
                sns.despine()
                plt.tight_layout()
                comp_prop_path = os.path.join(figures_dir, 'complexity_terms_proportion_time_series.png')
                plt.savefig(comp_prop_path, bbox_inches='tight', dpi=300)
                plt.close()
                print(f"Complexity terms proportion time series saved to {comp_prop_path}")
                # Plot complexity aversion (cluster) proportion series
                cluster_rows = []
                for cp, df_cp in giant_df.groupby('checkpoint'):
                    mask = df_cp['bias'].str.lower().str.contains(r'(complex|simp)')
                    mask = mask & (~df_cp['bias'].str.lower().str.contains('simpson'))
                    sub = df_cp[mask]
                    prop_sum = float(sub['proportion'].sum()) if not sub.empty else 0.0
                    cluster_rows.append({'checkpoint': float(cp), 'proportion': prop_sum})
                cdf = pd.DataFrame(cluster_rows).sort_values('checkpoint')
                if not cdf.empty:
                    cdf['epoch'] = cdf['checkpoint'] * (args.total_epochs / float(cdf['checkpoint'].max())) if float(cdf['checkpoint'].max()) > 0 else cdf['checkpoint']
                    plt.figure(figsize=(7, 3.5))
                    plt.plot(cdf['epoch'], cdf['proportion'], color='#E74C3C', alpha=0.95, linewidth=2.2)
                    if not cdf.empty:
                        x_last = float(cdf['epoch'].iloc[-1]); y_last = float(cdf['proportion'].iloc[-1])
                        plt.text(x_last, y_last, 'Complexity Aversion', color='#E74C3C', fontsize=10, ha='left', va='center', clip_on=False)
                    plt.xlim([0, args.total_epochs * 1.05])
                    plt.xlabel('Epoch')
                    plt.ylabel('Proportion')
                    sns.despine()
                    plt.tight_layout()
                    comp_cluster_prop_path = os.path.join(figures_dir, 'complexity_aversion_cluster_proportion_time_series.png')
                    plt.savefig(comp_cluster_prop_path, bbox_inches='tight', dpi=300)
                    plt.close()
                    print(f"Complexity aversion cluster proportion time series saved to {comp_cluster_prop_path}")
                # Plot complexity aversion (cluster) rank series
                rank_rows = []
                for cp, df_cp in giant_df.groupby('checkpoint'):
                    # cluster prop
                    mask = df_cp['bias'].str.lower().str.contains(r'(complex|simp)') & (~df_cp['bias'].str.lower().str.contains('simpson'))
                    sub = df_cp[mask]
                    cprop = float(sub['proportion'].sum()) if not sub.empty else 0.0
                    # rank cluster among all biases by proportion (1=highest)
                    greater = (df_cp['proportion'] > cprop).sum()
                    rank_rows.append({'checkpoint': float(cp), 'rank': int(greater) + 1})
                rdf = pd.DataFrame(rank_rows).sort_values('checkpoint')
                if not rdf.empty:
                    rdf['epoch'] = rdf['checkpoint'] * (args.total_epochs / float(rdf['checkpoint'].max())) if float(rdf['checkpoint'].max()) > 0 else rdf['checkpoint']
                    plt.figure(figsize=(7, 3.5))
                    plt.plot(rdf['epoch'], rdf['rank'], color='#27AE60', alpha=0.95, linewidth=2.2)
                    x_last = float(rdf['epoch'].iloc[-1]); y_last = float(rdf['rank'].iloc[-1])
                    plt.text(x_last, y_last, 'Complexity Aversion (Rank)', color='#27AE60', fontsize=10, ha='left', va='center', clip_on=False)
                    ax = plt.gca(); ax.invert_yaxis()
                    plt.xlabel('Epoch')
                    plt.ylabel('Relative Rank (1 = highest)')
                    sns.despine()
                    plt.tight_layout()
                    comp_cluster_rank_path = os.path.join(figures_dir, 'complexity_aversion_cluster_rank_time_series.png')
                    plt.savefig(comp_cluster_rank_path, bbox_inches='tight', dpi=300)
                    plt.close()
                    print(f"Complexity aversion cluster rank time series saved to {comp_cluster_rank_path}")
        except Exception as e:
            print(f"Warning: failed to build complexity term/cluster series: {e}")
        # Complexity vs simplicity rank time series
        rank_series_path = os.path.join(figures_dir, 'bias_rank_time_series_complexity_terms.png')
        plot_complexity_rank_time_series(giant_df, rank_series_path, total_epochs=args.total_epochs)
        print(f"Bias rank time series (complex/simp terms) saved to {rank_series_path}")
        # Save last checkpoint table similar to notebook
        if not giant_df.empty:
            last_cp = float(giant_df['checkpoint'].max())
            last_checkpoint_df = (giant_df[giant_df['checkpoint'] == last_cp]
                                  [['bias', 'count', 'proportion']]
                                  .sort_values(by='proportion', ascending=False))
            last_csv = os.path.join(figures_dir, 'last_checkpoint_biases_complexity_aversion.csv')
            last_checkpoint_df.to_csv(last_csv, index=False)
            print(f"Last checkpoint bias table saved to {last_csv}")
    except Exception as e:
        print(f"Warning: failed to build time series view: {e}")

    # Also generate top-K time series for sibling result folders if present
    try:
        base_dir = os.path.dirname(os.path.abspath(args.results_dir))
        sft_dir = os.path.join(base_dir, 'sft_finetuned')
        centaur_dir = os.path.join(base_dir, 'centaur_finetuned')
        # Use 6 epochs for SFT/Centaur and exact end-of-line label Y without jitter
        _generate_topk_for_dir(sft_dir, figures_dir, 6, args.top_k, 'sft_finetuned', exact_label_y=True)
        _generate_topk_for_dir(centaur_dir, figures_dir, 6, args.top_k, 'centaur_finetuned', exact_label_y=True)
    except Exception as e:
        print(f"Warning: failed to check additional result dirs: {e}")
    
    # Create bias counts plot
    counts_path = os.path.join(figures_dir, 'bias_counts.png')
    plot_bias_counts(thought_atoms, counts_path)
    print(f"Bias counts plot saved to {counts_path}")
    
    # Calculate and plot bias term evolution
    proportions = calculate_bias_proportions(thought_atoms, unique_terms)
    evolution_path = os.path.join(figures_dir, 'bias_evolution.png')
    plot_bias_evolution(proportions, evolution_path)
    print(f"Bias evolution plot saved to {evolution_path}")
    
    # Save validation results
    if validation_results:
        validation_file = os.path.join(figures_dir, 'bias_validation.json')
        with open(validation_file, 'w') as f:
            json.dump(validation_results, f, indent=2)
        print(f"\nValidation results saved to: {validation_file}")

if __name__ == "__main__":
    main() 