import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import login
from scipy.stats import beta
import matplotlib.pyplot as plt
import numpy as np
import os

def download_and_save_dataset(repo_name, save_dir='data'):
    """
    Download dataset from Hugging Face and save as CSV files.
    
    Parameters:
    -----------
    repo_name : str
        Name of the Hugging Face repository (e.g., 'xhb120633/choice_13k_ev_max')
    save_dir : str
        Directory to save the CSV files
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Download dataset
    print(f"Downloading dataset from {repo_name}...")
    dataset = load_dataset(repo_name)
    
    # Save train and test splits as CSV
    train_path = os.path.join(save_dir, 'c13k_ev_max_train.csv')
    test_path = os.path.join(save_dir, 'c13k_ev_max_test.csv')
    
    # Convert to pandas DataFrame and save
    dataset['train'].to_pandas().to_csv(train_path, index=False)
    dataset['test'].to_pandas().to_csv(test_path, index=False)
    
    print(f"Dataset saved to {save_dir}/")
    print(f"Train data: {train_path}")
    print(f"Test data: {test_path}")

# Download main dataset
download_and_save_dataset("xhb120633/choice_13k_ev_max")



# Load the downloaded datasets
df_train = pd.read_csv('data/c13k_train.csv')
df_test = pd.read_csv('data/c13k_test.csv')

alpha = 5
beta_param = 6

# 定义平滑函数
def smooth_brate_with_sampled_lambda(brate, alpha=2, beta_param=8):
    lam = beta.rvs(alpha, beta_param)
    return (1 - lam) * brate + lam * 0.5

def visualize_brate_distribution(df):
    plt.figure(figsize=(8, 5))
    plt.hist(df['bRate'], bins=30, edgecolor='black', color='skyblue')
    plt.axvline(0.5, color='red', linestyle='--', label='Decision Boundary (0.5)')
    plt.title('Smoothed bRate Distribution (Beta Smoothing)')
    plt.xlabel('Smoothed bRate')
    plt.ylabel('Count')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 2. Add split column to each dataframe
df_train['split'] = 'train'
df_test['split'] = 'test'

# shuffle both df_train and df_test with seed 3000
df_train = df_train.sample(frac=1, random_state=3000)
df_test = df_test.sample(frac=1, random_state=3000)

# combine df_train and df_test
df_combined = pd.concat([df_train, df_test], ignore_index=True)

# modify the dataset. 
# making a complete dataset wkth EV_min
# first transform the brate to either 0 or 1 with 0.5 as the threshold
df_combined['bRate'] = df_combined['bRate'].apply(lambda x: 1 if x > 0.5 else 0)

# Fix: Use a lambda function that takes the row as input to access both columns
df_combined['bRate'] = df_combined.apply(lambda row: 1-row['bRate'] if row['ev_relation'] == 'ev_conflict' else row['bRate'], axis=1)

df_combined['bRate'] = df_combined['bRate'].apply(
    lambda x: smooth_brate_with_sampled_lambda(x, alpha=alpha, beta_param=beta_param)
)

visualize_brate_distribution(df_combined)


# print the size of df train, df test, and df combined
print(f"df_train size: {df_train.shape}")
print(f"df_test size: {df_test.shape}")
print(f"df_combined size: {df_combined.shape}")

# 4. Create a DatasetDict with train and test splits
# First convert to a Hugging Face Dataset
dataset = Dataset.from_pandas(df_combined)

# Split the dataset according to the 'split' column
train_dataset = dataset.filter(lambda example: example['split'] == 'train')
test_dataset = dataset.filter(lambda example: example['split'] == 'test')

# Create a DatasetDict
dataset_dict = DatasetDict({
    'train': train_dataset, 
    'test': test_dataset
})

# 5. Log in to Hugging Face (this will prompt for your token)
login()

# 6. Push to Hugging Face Hub
dataset_dict.push_to_hub(
    "xhb120633/choice_13k_ev_max",  # Replace with your desired repo name
    private=True,  # Set to True if you want a private dataset
)

print("Dataset uploaded successfully to the Hugging Face Hub!")

# Create uniform dataset - assign bRate with uniform distribution
print("Creating uniform dataset...")

# Create a copy of the combined dataset for uniform processing
df_uniform = df_combined.copy()

# Set random seed for reproducibility
np.random.seed(42)

# Assign bRate values using uniform distribution (0 to 1)
df_uniform['bRate'] = np.random.uniform(0, 1, size=len(df_uniform))

# Visualize the uniform bRate distribution
def visualize_uniform_brate_distribution(df):
    plt.figure(figsize=(8, 5))
    plt.hist(df['bRate'], bins=30, edgecolor='black', color='lightgreen')
    plt.axvline(0.5, color='red', linestyle='--', label='Decision Boundary (0.5)')
    plt.title('Uniform bRate Distribution')
    plt.xlabel('bRate (Uniform Distribution)')
    plt.ylabel('Count')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

visualize_uniform_brate_distribution(df_uniform)

# Create a Hugging Face Dataset from the uniform dataframe
uniform_dataset = Dataset.from_pandas(df_uniform)

# Split the uniform dataset according to the 'split' column
uniform_train_dataset = uniform_dataset.filter(lambda example: example['split'] == 'train')
uniform_test_dataset = uniform_dataset.filter(lambda example: example['split'] == 'test')

# Create a DatasetDict for uniform dataset
uniform_dataset_dict = DatasetDict({
    'train': uniform_train_dataset, 
    'test': uniform_test_dataset
})

# Push uniform dataset to Hugging Face Hub
uniform_dataset_dict.push_to_hub(
    "xhb120633/choice_13k_uniform",  # Repository name for uniform dataset
    private=True,  # Set to True if you want a private dataset
)

print("Uniform dataset uploaded successfully to the Hugging Face Hub!")
print(f"Uniform dataset size: {df_uniform.shape}")

# load reference dataset
ref_data = pd.read_csv('C:/Users/Hanbo/Documents/GitHub/rl_reasoning/data/c13k_data_for_evaluation.csv')

# based on the reference data, choose 30 EV-congruent and 30 EV-conflicted questions, which must appear in the df_test

# from df_test, randomly choose 30 EV-congruent and 30 EV-conflicted questions with fixed seed
EV_congruent_df = df_test[df_test['ev_relation'] == 'ev_congruent']
EV_conflicted_df = df_test[df_test['ev_relation'] == 'ev_conflict']

EV_congruent_df = EV_congruent_df.sample(5, random_state=42)
EV_conflicted_df = EV_conflicted_df.sample(5, random_state=42)

# merge the two dataframes
EV_df = pd.concat([EV_congruent_df, EV_conflicted_df], ignore_index=True)



# add 1854, 11493, 54 of question id from df_train and df_test to EV_df
tmp_data1 = df_train[df_train['problemId'].isin([1854, 11493, 54])]
#drop duplicate rows
tmp_data1 = tmp_data.drop_duplicates(subset=['problemId'])

# find in df_test
tmp_data2 = df_test[df_test['problemId'].isin([1854, 11493, 54])]
#drop duplicate rows
tmp_data2 = tmp_data2.drop_duplicates(subset=['problemId'])

# merge the two dataframes
EV_df = pd.concat([EV_df, tmp_data1, tmp_data2], ignore_index=True)

# shuffle with fixed seed
EV_df = EV_df.sample(frac=1, random_state=42)

# make another huggingface dataset from EV_df and push to hub
EV_dataset = Dataset.from_pandas(EV_df)
EV_dataset.push_to_hub(
    "xhb120633/c13k-dummy-eval",  # Replace with your desired repo name
    private=True,  # Set to True if you want a private dataset
)

# plot the distribution of bRate in EV_df
import matplotlib.pyplot as plt

# Plot the distribution of bRate
plt.figure(figsize=(10, 6))
plt.hist(EV_df['bRate'], bins=20, edgecolor='black')
plt.title('Distribution of bRate in EV_df')
plt.xlabel('bRate')
plt.ylabel('Frequency')
plt.show()


# load dataset






