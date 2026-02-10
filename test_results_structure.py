import os
import json
from pathlib import Path

def examine_results_structure(results_dir: str):
    """
    Examine the structure of evaluation results files.
    
    Args:
        results_dir: Path to the results directory
    """
    print(f"\nExamining results directory: {results_dir}")
    
    # List all items in the results directory
    print("\nContents of results directory:")
    for item in os.listdir(results_dir):
        item_path = os.path.join(results_dir, item)
        print(f"\n{item}:")
        if os.path.isdir(item_path):
            print("  Type: Directory")
            # List contents of the directory
            for subitem in os.listdir(item_path):
                subitem_path = os.path.join(item_path, subitem)
                print(f"  - {subitem}:")
                if os.path.isdir(subitem_path):
                    print("    Type: Directory")
                    # Check for detailed_results.jsonl
                    results_file = os.path.join(subitem_path, "detailed_results.jsonl")
                    if os.path.exists(results_file):
                        print(f"    Found detailed_results.jsonl")
                        # Read first line to show structure
                        with open(results_file, 'r') as f:
                            first_line = f.readline().strip()
                            print(f"    First line structure: {first_line[:200]}...")
        else:
            print("  Type: File")
    
    # Check for checkpoint summary
    summary_path = os.path.join(results_dir, "checkpoint_evaluation_summary.json")
    if os.path.exists(summary_path):
        print("\nFound checkpoint summary file")
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            print(f"Number of checkpoints: {len(summary.get('checkpoints', []))}")
            if summary.get('checkpoints'):
                print("\nFirst checkpoint structure:")
                print(json.dumps(summary['checkpoints'][0], indent=2))

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Examine evaluation results structure')
    parser.add_argument('--results_dir', type=str, required=True,
                      help='Directory containing evaluation results')
    
    args = parser.parse_args()
    
    # Get the absolute path of the script's directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Convert relative path to absolute path
    results_dir = os.path.abspath(os.path.join(script_dir, args.results_dir))
    
    examine_results_structure(results_dir)

if __name__ == "__main__":
    main() 