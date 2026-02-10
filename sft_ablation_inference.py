import logging
import os
import re
import json
import yaml
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser
from datasets import load_dataset
from torch.utils.data import DataLoader


@dataclass
class ModelConfig:
    name_or_path: str
    tokenizer_name_or_path: Optional[str]
    torch_dtype: str
    trust_remote_code: bool = True
    model_revision: str = "main"


@dataclass
class InferenceConfig:
    batch_size: int
    num_samples_per_question: int
    max_new_tokens: int
    temperature: float
    save_results: bool
    output_dir: str
    sft_results_dir: Optional[str] = None
    sft_source: str = "sft"  # "sft" or "centaur"


@dataclass
class VLLMConfig:
    enabled: bool
    tensor_parallel_size: Optional[int]
    gpu_memory_utilization: float
    max_num_batched_tokens: int
    max_num_seqs: int
    enforce_eager: bool
    max_model_len: Optional[int] = None
    quantization: Optional[str] = None
    dtype: Optional[str] = None


@dataclass
class DatasetConfig:
    id_or_path: str
    split: str


@dataclass
class LoggingConfig:
    log_level: str
    log_sample_rate: float


@dataclass
class Config:
    model: ModelConfig
    inference: InferenceConfig
    vllm: VLLMConfig
    dataset: DatasetConfig
    logging: LoggingConfig

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        with open(yaml_path, "r") as f:
            cfg = yaml.safe_load(f)
        # Allow extra keys and defaults
        def pick(dc, d):
            fields = getattr(dc, "__annotations__", {}).keys()
            return {k: v for k, v in (d or {}).items() if k in fields}
        return cls(
            model=ModelConfig(**pick(ModelConfig, cfg.get("model"))),
            inference=InferenceConfig(**pick(InferenceConfig, cfg.get("inference"))),
            vllm=VLLMConfig(**pick(VLLMConfig, cfg.get("vllm"))),
            dataset=DatasetConfig(**pick(DatasetConfig, cfg.get("dataset"))),
            logging=LoggingConfig(**pick(LoggingConfig, cfg.get("logging"))),
        )


@dataclass
class ConfigArguments:
    config: str = field(
        metadata={"help": "Path to the YAML configuration file"}
    )


def setup_logging(config: LoggingConfig) -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=getattr(logging, config.log_level.upper()),
    )
    logger = logging.getLogger(__name__)
    return logger


def remove_trailing_json_block(text: str) -> str:
    text = re.sub(r"```json\s*({[\s\S]*?})\s*```\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE).strip()
    text = re.sub(r"\{[\s\S]*?\}\s*$", "", text).strip()
    return text


def find_latest_results_dir(base_dir: str) -> str:
    if not os.path.isdir(base_dir):
        raise ValueError(f"SFT results dir not found: {base_dir}")
    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    if not subdirs:
        raise ValueError(f"No timestamp subdirs under: {base_dir}")
    latest = max(subdirs)
    return os.path.join(base_dir, latest)


def load_sft_results(results_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Load SFT inference results (detailed_results.jsonl) and map question_id -> reasoning_trace.
    """
    results_file = os.path.join(results_dir, "detailed_results.jsonl")
    if not os.path.exists(results_file):
        raise ValueError(f"detailed_results.jsonl not found: {results_file}")
    qid_to_cot: Dict[str, Dict[str, Any]] = {}
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            qid = str(obj.get("question_id"))
            samples = obj.get("samples", [])
            if not samples:
                continue
            # Take the first (SFT run usually has one sample)
            completion = samples[0].get("completion", "")
            cot = remove_trailing_json_block(completion)
            qid_to_cot[qid] = {
                "reasoning_trace": cot,
                "meta": samples[0],
            }
    return qid_to_cot


def generate_prompt_with_injected_cot(tokenizer: AutoTokenizer, task_context: str, reasoning_trace: str, bRate: float, bRate_std: float):
    """
    Prompt format: inject CoT then immediately start JSON to elicit final numbers.
    """
    r1_prefix = [
        {
            "role": "user",
            "content": (
                "You are a knowledgeable and insightful psychological theorist, skilled in analyzing human behavior, "
                "cognition, and decision-making. You will be shown two options, A and B. "
                "Your task is to estimate the proportion of people who will choose each option. "
                "First, explain your reasoning step by step. "
                "Then, provide your final estimates in JSON format, ensuring that: "
                '"option_A" represents the percentage of people choosing Option A; '
                '"option_B" represents the percentage of people choosing Option B; '
                "The values must be numbers between 0 and 100 (inclusive); "
                'The sum of "option_A" and "option_B" must equal 100.\n\n'
                "Now, analyze the following decision-making task and predict the proportion of participants "
                "who will choose each option:\n\n"
                f"{task_context}"
            ),
        },
        {
            "role": "assistant",
            "content": (
                f"{reasoning_trace}\n\n"
                "```json\n"
                "{\n"
                '  "option_A": '
            ),
        },
    ]
    return {
        "prompt": tokenizer.apply_chat_template(r1_prefix, tokenize=False, continue_final_message=True),
        "bRate": bRate,
        "bRate_std": bRate_std,
    }


def evaluate(config: Config, logger: logging.Logger):
    # Initialize tokenizer
    tok_path = config.model.tokenizer_name_or_path or config.model.name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tok_path,
        trust_remote_code=config.model.trust_remote_code,
        revision=config.model.model_revision,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    logger.info(f"Loading dataset: {config.dataset.id_or_path}")
    raw_dataset = load_dataset(config.dataset.id_or_path, split=config.dataset.split)
    logger.info(f"Loaded {len(raw_dataset)} examples")

    # Resolve SFT results base dir
    base_results_dir = config.inference.sft_results_dir
    if not base_results_dir:
        if config.inference.sft_source.lower() == "centaur":
            base_results_dir = "./results/eval_results/centaur_inference/base_model"
        else:
            base_results_dir = "./results/eval_results/sft_inference/base_model"
    # Load latest SFT results
    latest_dir = find_latest_results_dir(base_results_dir)
    logger.info(f"Using SFT results from: {latest_dir}")
    sft_results = load_sft_results(latest_dir)

    # Build mapping by problemId (dataset provides 'problemId')
    def build_prompt(example):
        qid = str(example["problemId"])
        cot = sft_results.get(qid, {}).get("reasoning_trace", "")
        return generate_prompt_with_injected_cot(
            tokenizer=tokenizer,
            task_context=example["text"],
            reasoning_trace=cot,
            bRate=example["bRate"],
            bRate_std=example.get("bRate_std", 0.0),
        )

    dataset = raw_dataset.map(build_prompt)
    logger.info(f"Prepared prompts with injected SFT CoT for {len(dataset)} examples")

    # Init model
    if config.vllm.enabled:
        from vllm import LLM, SamplingParams
        import logging as vllm_logging
        vllm_logger = logging.getLogger("vllm")
        original_vllm_level = vllm_logger.level
        vllm_logger.setLevel(logging.WARNING)
        tp = config.vllm.tensor_parallel_size or torch.cuda.device_count()
        logger.info(f"Initializing vLLM with {tp} GPUs")
        llm = LLM(
            model=config.model.name_or_path,
            tensor_parallel_size=tp,
            gpu_memory_utilization=config.vllm.gpu_memory_utilization,
            max_num_batched_tokens=config.vllm.max_num_batched_tokens,
            max_num_seqs=config.vllm.max_num_seqs,
            enforce_eager=config.vllm.enforce_eager,
            trust_remote_code=config.model.trust_remote_code,
            disable_log_stats=True,
        )
        sampling_params = SamplingParams(
            n=config.inference.num_samples_per_question,
            temperature=config.inference.temperature,
            max_tokens=config.inference.max_new_tokens,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            config.model.name_or_path,
            torch_dtype=getattr(torch, config.model.torch_dtype),
            device_map="auto",
            trust_remote_code=config.model.trust_remote_code,
            revision=config.model.model_revision,
        )
        model.eval()

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    out_dir = os.path.join(config.inference.output_dir, "sft_ablation", timestamp)
    os.makedirs(out_dir, exist_ok=True)
    results_file = os.path.join(out_dir, "detailed_results.jsonl") if config.inference.save_results else None

    # Dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=config.inference.batch_size,
        shuffle=False,
        collate_fn=lambda batch: {k: [item[k] for item in batch] for k in batch[0].keys()},
    )

    def extract_prediction(completion: str) -> Optional[Dict[str, float]]:
        m = re.search(r"```json\s*({[\s\S]*?})\s*```", completion)
        if not m:
            return None
        try:
            return json.loads(m.group(1))
        except Exception:
            return None

    total = 0
    if config.vllm.enabled:
        from tqdm import tqdm
        iterator = tqdm(dataloader, desc="Processing batches")
        for batch in iterator:
            prompts = batch["prompt"]
            brates = batch["bRate"]
            brate_stds = batch["bRate_std"]
            qids = batch["problemId"]
            outputs = llm.generate(prompts, sampling_params)
            completions = [o.outputs[0].text for o in outputs]
            for i, comp in enumerate(completions):
                result = {
                    "question_id": str(qids[i]),
                    "prompt": prompts[i],
                    "injected_cot": sft_results.get(str(qids[i]), {}).get("reasoning_trace", ""),
                    "completion": comp,
                    "completion_prediction": extract_prediction(comp),
                    "bRate": brates[i],
                    "bRate_std": brate_stds[i],
                }
                if results_file:
                    with open(results_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(result) + "\n")
                total += 1
        vllm_logger.setLevel(original_vllm_level)
    else:
        from tqdm import tqdm
        iterator = tqdm(dataloader, desc="Processing batches")
        for batch in iterator:
            prompts = batch["prompt"]
            brates = batch["bRate"]
            brate_stds = batch["bRate_std"]
            qids = batch["problemId"]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=config.inference.max_new_tokens,
                    temperature=config.inference.temperature,
                    do_sample=True,
                )
            completions = tokenizer.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, comp in enumerate(completions):
                result = {
                    "question_id": str(qids[i]),
                    "prompt": prompts[i],
                    "injected_cot": sft_results.get(str(qids[i]), {}).get("reasoning_trace", ""),
                    "completion": comp,
                    "completion_prediction": extract_prediction(comp),
                    "bRate": brates[i],
                    "bRate_std": brate_stds[i],
                }
                if results_file:
                    with open(results_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(result) + "\n")
                total += 1

    logging.info(f"SFT ablation inference completed. Samples processed: {total}")
    logging.info(f"Results saved to: {out_dir}")


def main():
    parser = HfArgumentParser([ConfigArguments])
    import sys
    if len(sys.argv) == 2 and sys.argv[1].endswith(".yaml"):
        config = Config.from_yaml(sys.argv[1])
    else:
        args, = parser.parse_args_into_dataclasses()
        config = Config.from_yaml(args.config)
    logger = setup_logging(config.logging)
    evaluate(config, logger)


if __name__ == "__main__":
    main()


