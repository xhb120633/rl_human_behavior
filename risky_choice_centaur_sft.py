import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import get_peft_model, LoraConfig
import os
import argparse
import re
import pandas as pd

# Enable online mode by default; allow WANDB to stay disabled
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["WANDB_DISABLED"] = "true"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sft_style",
        type=str,
        default="sft",
        choices=["sft", "centaur"],
        help="Choose which text style to train on: 'sft' uses 'sft_text'; 'centaur' uses 'centaur_text' with << >> masking."
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model or local path to load (offline-friendly)."
    )
    parser.add_argument(
        "--local_files_only",
        type=str,
        default="false",
        help="If true, do not try to reach HF; require local files."
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="HF token if using gated/private repos."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional explicit output directory. If not set, will use a style-specific default."
    )
    return parser.parse_args()

args = parse_args()

local_only_flag = str(args.local_files_only).lower() in ["1", "true", "yes"]

# Load your base model (supports local path or HF id)
model = AutoModelForCausalLM.from_pretrained(
    args.model_name_or_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map="auto",
    local_files_only=local_only_flag,
    token=args.hf_token or os.environ.get("HF_TOKEN"),
)

# Configure QLoRA (low-rank adapters)
lora_config = LoraConfig(
    r=32,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    task_type="CAUSAL_LM",
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    args.model_name_or_path,
    local_files_only=local_only_flag,
    token=args.hf_token or os.environ.get("HF_TOKEN"),
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Custom dataset for prompts and human responses
class CustomBehaviorDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=1024, sft_style: str = "sft"):
        """
        data: list of dicts, each with:
              - "prompt": a full prompt string (includes instructions, trial history, etc.)
              - "action_indices": a list of token positions corresponding to human responses
              - optionally "sft_text" or "centaur_text" if loaded from SFT CSV
        tokenizer: the tokenizer instance
        max_length: maximum token length for each sample
        sft_style: "sft" uses 'sft_text' column; "centaur" uses 'centaur_text' with << >> masking
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sft_style = sft_style
        self.text_field = "sft_text" if sft_style == "sft" else "centaur_text"

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        # Choose source text: prefer SFT columns if present, else fallback to 'prompt'
        text = sample.get(self.text_field, sample.get("prompt", ""))
        action_indices = sample.get("action_indices", None)  # Optional list of token positions for human responses
        
        # Tokenize the full prompt
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt"
        )
        input_ids = encoding.input_ids.squeeze(0)
        offsets = encoding.offset_mapping.squeeze(0).tolist()
        
        # Build labels according to sft_style
        if self.sft_style == "centaur":
            # Mask only tokens inside << >> spans
            labels = torch.full_like(input_ids, -100)
            spans = [(m.start(), m.end()) for m in re.finditer(r'<<(.*?)>>', text)]
            for token_index, (start_offset, end_offset) in enumerate(offsets):
                # Skip special tokens where offsets can be (0, 0)
                if start_offset == 0 and end_offset == 0:
                    continue
                for span_start, span_end in spans:
                    if start_offset > span_start and end_offset < span_end:
                        labels[token_index] = input_ids[token_index]
                        break
        else:
            # Default SFT: if action_indices provided, supervise only those positions; else supervise all tokens
            if action_indices is not None:
                labels = torch.full_like(input_ids, -100)
                for pos in action_indices:
                    if 0 <= pos < len(input_ids):
                        labels[pos] = input_ids[pos]
            else:
                labels = input_ids.clone()

        return {
            "input_ids": input_ids,
            "attention_mask": encoding.attention_mask.squeeze(0),
            "labels": labels
        }

# Load full SFT dataset generated by data_sft.py
csv_path = "data/c13k_curriculum_deduplicate_train_sft.csv"
df = pd.read_csv(csv_path)
records = df[["sft_text", "centaur_text"]].fillna("").to_dict(orient="records")
dataset = CustomBehaviorDataset(records, tokenizer, max_length=1024, sft_style=args.sft_style)

# Data collator: pads the sequences for batching
def data_collator(features):
    batch = tokenizer.pad(features, return_tensors="pt")
    return batch

# Choose output directory based on style (allow override)
default_output_dir = "./sft_finetuned" if args.sft_style == "sft" else "./centaur_finetuned"
resolved_output_dir = args.output_dir if args.output_dir else default_output_dir

# Training arguments (the Trainer automatically uses multiple GPUs if available)
training_args = TrainingArguments(
    output_dir=resolved_output_dir,
    overwrite_output_dir=True,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=6,
    learning_rate=1e-5,
    save_steps=200,
    bf16=True,
    gradient_checkpointing=False,
    remove_unused_columns=True,
    logging_steps=10,
    report_to="none",
)

# Initialize Trainer (multi-GPU support is handled automatically)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

if __name__ == "__main__":
    # Launch training
    trainer.train()
