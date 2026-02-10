import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from datasets import load_from_disk
from trl import SFTConfig, SFTTrainer
import re
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["WANDB_DISABLED"] = "true"

CENTAUR_SFT = False # SFT the Centaur way or not
model_dir = "/scratch/gpfs/jz5204/.cache/huggingface/hub/man_Gemma2B"  #Gemma-2-2B-Instruct
train_folder = "human_data/hf_files/sft_train_gemma" # training data folder (dedpulicated version of RL curriculum)

if "Qwen7B" in model_dir:
    model_name = "qwen/Qwen-2.5-7B-Instruct"
    output_dir = "outputs/Qwen-7B-SFT"
    run_name = "Qwen-2.5-7B-SFT-choices13k"
elif "Gemma2B" in model_dir:
    model_name = "google/Gemma-2-2B-Instruct"
    output_dir = "outputs/Gemma-2B-SFT"
    run_name = "Gemma-2-2B-SFT-choices13k"
if CENTAUR_SFT:
    output_dir = output_dir + '-Centaur'

print('-'*20,f'OUTPUT_DIR={output_dir}')

model = AutoModelForCausalLM.from_pretrained(
    model_dir, 
    torch_dtype=torch.bfloat16,
    attn_implementation="eager", # For Gemma, eager attention is recommended over flash_attention
    # attn_implementation="flash_attention_2",
    device_map=None,
    local_files_only=True,
).to("cuda")
print(model)
tokenizer = AutoTokenizer.from_pretrained(model_dir, 
                                          local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

# Prepare training data
train_dataset = load_from_disk(train_folder)
train_dataset = train_dataset.shuffle(seed=3000) # shuffle the training set
print(train_dataset.column_names)
if CENTAUR_SFT:
    def tokenize_and_mask(text): #Centaur customized training data format
        matches = list(re.finditer(r'<<(.*?)>>', text))
        supervised_spans = [(m.start(), m.end()) for m in matches]
        encoding = tokenizer(text, return_offsets_mapping=True)  # Tokenize with offset mappings
        labels = [-100] * len(encoding.input_ids)  # Initialize all labels to -100 (masked out)
        for idx, (start_offset, end_offset) in enumerate(encoding.offset_mapping):
            if start_offset == 0 and end_offset == 0:
                continue
            for span_start, span_end in supervised_spans:
                if start_offset > span_start and end_offset < span_end:
                    labels[idx] = encoding.input_ids[idx]  # Unmask token if inside << and >>
                    break  # No need to check other spans once matched
        encoding['labels'] = labels
        encoding.pop('offset_mapping')  # Remove offset mapping since it's no longer needed
        return encoding
    sample_text = "<|im_start|>Predict the <<next token>> in this sentence."
    encoding = tokenize_and_mask(sample_text)
    print(tokenizer.convert_ids_to_tokens(encoding.input_ids))
    print(encoding.labels)
    tokenized_train_dataset = train_dataset.map(lambda x: tokenize_and_mask(x["centaur_text"]),
                                                batched=False)
    print('\n\n\n\n')
    for item in tokenized_train_dataset.select(range(1)):
        print(item)
        print('-'*20, 'text', item['centaur_text'])
        print('-'*20, 'input_ids', item['input_ids'])
        print('-'*20, 'attention_mask', item['attention_mask'])
        print('-'*20, 'labels', item['labels'])
    tokenized_train_dataset = tokenized_train_dataset.remove_columns(
        [col for col in tokenized_train_dataset.column_names if col not in ["input_ids", "attention_mask", "labels"]]
    )
else:
    def tokenize_func(batch):
        return tokenizer(batch['sft_text'], truncation=True, padding=False)
    tokenized_train_dataset = train_dataset.map(tokenize_func,
                                                batched=False)
    tokenized_train_dataset = tokenized_train_dataset.remove_columns(
        [col for col in tokenized_train_dataset.column_names if col not in ["input_ids", "attention_mask"]]
    )

print(tokenized_train_dataset)

# SFT details
sft_training_args = SFTConfig(
    output_dir=output_dir,
    overwrite_output_dir=True,
    num_train_epochs=6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,
    save_steps=200,
    bf16=True,
    gradient_checkpointing=False,
    remove_unused_columns=True,
    report_to="none"
)

peft_config = LoraConfig(
    r=32,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    task_type="CAUSAL_LM",
    lora_dropout=0.05,
)

sft_trainer = SFTTrainer(
    model=model,
    args=sft_training_args,
    train_dataset=tokenized_train_dataset,
    peft_config=peft_config,
)
sft_trainer.train()


