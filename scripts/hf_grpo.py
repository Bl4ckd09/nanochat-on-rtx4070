"""Train a Hugging Face causal LM with GRPO on GSM8K train."""

import argparse
import json
import math
import time
from pathlib import Path

from scripts.hf_gsm8k_eval import STOP_STRINGS, build_prompt, final_answer_lenient
from scripts.hf_self_data import _marker_key
from tasks.gsm8k import extract_answer


def answer_reward(text, reference):
    if not isinstance(text, str):
        return 0.0
    marker = _marker_key(extract_answer(text))
    if marker is None or marker != _marker_key(reference):
        return 0.0
    try:
        target = float(marker)
    except ValueError:
        return 0.0
    return float(math.isfinite(target) and final_answer_lenient(text) == target)


def gsm8k_reward(completions, reference, **kwargs):
    return [answer_reward(text, ref) for text, ref in zip(completions, reference, strict=True)]


def build_dataset_rows(rows):
    return [
        {"prompt": build_prompt(row["question"], []), "reference": extract_answer(row["answer"])}
        for row in rows
    ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--problems-per-step", type=int, default=64)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--vllm-memory", type=float, default=0.25)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for name in ("steps", "problems_per_step", "micro_batch", "max_new_tokens"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_generations < 2:
        parser.error("--num-generations must be at least 2")
    if (args.problems_per_step * args.num_generations) % args.micro_batch:
        parser.error("--problems-per-step * --num-generations must be divisible by --micro-batch")
    return args


def _finite_log(value):
    if isinstance(value, dict):
        return {key: _finite_log(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_log(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def train(args):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from tasks.gsm8k import GSM8K

    dataset = Dataset.from_list(build_dataset_rows(GSM8K("main", "train").ds))
    config = GRPOConfig(
        output_dir=str(args.out_dir / "checkpoints"),
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_memory,
        vllm_max_model_length=2048,
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.problems_per_step * args.num_generations // args.micro_batch,
        num_generations=args.num_generations,
        max_completion_length=args.max_new_tokens,
        temperature=1.0,
        generation_kwargs={"stop": STOP_STRINGS},
        bf16=True,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        weight_decay=0.0,
        seed=args.seed,
        model_init_kwargs={"dtype": torch.float32},
        logging_steps=1,
        report_to="none",
        save_strategy="steps",
        save_steps=50,
        save_only_model=True,
        save_total_limit=1,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    trainer = GRPOTrainer(
        model=args.model, args=config, reward_funcs=gsm8k_reward,
        train_dataset=dataset, processing_class=tokenizer,
    )
    started = time.perf_counter()
    trainer.train()
    seconds_train = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3

    trainer.model.to(dtype=torch.bfloat16).save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    stats = {
        "args": {**vars(args), "out_dir": str(args.out_dir)},
        "seconds_train": seconds_train,
        "peak_memory_gb": peak,
        "log_history": _finite_log(trainer.state.log_history),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
