import pandas as pd
from datasets import Dataset, DatasetDict
from huggingface_hub import login

# Paths to the CSVs to upload
TRAIN_CSV_PATH = "data/c13k_curriculum_deduplicate_train_complexity_aversion.csv"
TEST_CSV_PATH = "data/c13k_curriculum_deduplicate_test_complexity_aversion.csv"

# Target repo on Hugging Face Hub (change if needed)
HF_REPO_ID = "xhb120633/c13k_curriculum_complexity_aversion"

def main():
    # Optional: login() will use HF_TOKEN env var if available, or prompt interactively
    # login()

    # Load CSVs without transformations
    df_train = pd.read_csv(TRAIN_CSV_PATH)
    df_test = pd.read_csv(TEST_CSV_PATH)

    # Create HF Datasets directly from provided splits
    ds_train = Dataset.from_pandas(df_train)
    ds_test = Dataset.from_pandas(df_test)

    dataset_dict = DatasetDict({
        "train": ds_train,
        "test": ds_test
    })

    # Push to Hub
    dataset_dict.push_to_hub(HF_REPO_ID, private=True)
    print(f"Pushed train/test dataset to: {HF_REPO_ID}")

if __name__ == "__main__":
    main()


