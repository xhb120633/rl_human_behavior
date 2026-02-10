"""
Convert human training data to a dataset that can be used for SFT training
"""

import pandas as pd
try:
    from utils import get_sft_prefix
except Exception:
    # Fallback if utils.get_sft_prefix is unavailable on the cluster
    def get_sft_prefix():
        return ""
from transformers import AutoTokenizer
from dataclasses import dataclass
from trl import TrlParser, ModelConfig
import os

SFT_PREFIX = get_sft_prefix()

@dataclass
class ScriptArguments:
    # Default paths aligned with repo layout; override via CLI if needed.
    input_csv: str = "data/c13k_curriculum_deduplicate_train.csv"
    output_csv: str = "data/c13k_curriculum_deduplicate_train_sft.csv"
    tokenizer_name_or_path: str = None
    hf_token: str = None
    local_files_only: bool = False

def build_and_save_sft_dataset(tokenizer: AutoTokenizer, input_csv: str, output_csv: str):
    # Generate SFT text based on RL's training problems (deduplicated)
    df = pd.read_csv(input_csv)
    print('number of training problems:', len(df))

    sft_texts, centaur_texts = [], []
    for _, row in df.iterrows():
        gamble_text = row['text']
        bRate = row['bRate']
        sft_answer = """\n```json\n""" +\
                        """{\n"""+\
                        f"""  "option_A": {100-int(bRate*100)},\n"""+\
                        f"""  "option_B": {int(bRate*100)}\n"""+\
                        """}\n""" +\
                        """```"""
        sft_chat = [
                        # {'role': 'system', 'content': ''}, # Some models may not support system message
                        {'role': 'user', 'content': SFT_PREFIX + gamble_text},
                        {'role': 'assistant', 'content': sft_answer}
                    ]
        sft_text = tokenizer.apply_chat_template(sft_chat, tokenize=False)
        sft_texts.append(sft_text)

        centaur_answer = """\n```json\n""" +\
                        """{\n"""+\
                        f"""  "option_A": <<{100-int(bRate*100)}>>,\n"""+\
                        f"""  "option_B": <<{int(bRate*100)}>>\n"""+\
                        """}\n""" +\
                        """```"""
        centaur_chat = [
                        # {'role': 'system', 'content': ''}, # Some models may not support system message
                        {'role': 'user', 'content': SFT_PREFIX + gamble_text},
                        {'role': 'assistant', 'content': centaur_answer}
                       ]
        centaur_text = tokenizer.apply_chat_template(centaur_chat, tokenize=False)
        centaur_texts.append(centaur_text)

    df['sft_text'] = sft_texts
    df['centaur_text'] = centaur_texts
    df.to_csv(output_csv, index=False)
    print(f"SFT dataset saved to: {output_csv}")


def main():
    parser = TrlParser((ModelConfig, ScriptArguments))
    model_args, script_args = parser.parse_args_and_config()

    tokenizer = AutoTokenizer.from_pretrained(
        script_args.tokenizer_name_or_path if script_args.tokenizer_name_or_path else model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        local_files_only=script_args.local_files_only,
        token=script_args.hf_token or os.environ.get("HF_TOKEN")
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    build_and_save_sft_dataset(
        tokenizer=tokenizer,
        input_csv=script_args.input_csv,
        output_csv=script_args.output_csv
    )


if __name__ == "__main__":
    main()
