"""Evaluate GSM8K accuracy, completion length, and gold-answer loss."""

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import mean

import torch

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_init
from nanochat.engine import Engine
from nanochat.tail_filter import per_example_loss
from tasks.gsm8k import GSM8K


def pass_at_k(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


@torch.inference_mode()
def evaluate(args):
    started = time.perf_counter()
    device_type = autodetect_device_type()
    _, _, _, _, device = compute_init(device_type, seed=args.seed)
    model, tokenizer, _ = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    engine = Engine(model, tokenizer)
    task = GSM8K(subset="main", split="test")
    limit = len(task) if args.max_problems is None else min(len(task), args.max_problems)
    records = []
    generated_tokens = 0
    generation_seconds = 0.0
    printed = 0

    def save():
        gold = torch.tensor([r["gold_loss"] for r in records], dtype=torch.float64)
        percentiles = gold.quantile(gold.new_tensor([0.5, 0.9, 0.95])).tolist()
        report = {
            "source": args.source,
            "model_tag": args.model_tag,
            "step": args.step,
            "seed": args.seed,
            "num_samples": 0 if args.skip_generation else args.num_samples,
            "problems_evaluated": len(records),
            "gold_loss_mean": gold.mean().item(),
            **{f"gold_loss_p{p}": value for p, value in zip((50, 90, 95), percentiles)},
            "seconds": time.perf_counter() - started,
            "generated_tokens_per_second": generated_tokens / generation_seconds if generation_seconds else None,
            "problems": records,
        }
        for k in (1, 2, 4, 8, 16):
            report[f"pass@{k}"] = None if args.skip_generation or k > args.num_samples else mean(
                r["n_correct"] / args.num_samples if k == 1 else pass_at_k(args.num_samples, r["n_correct"], k)
                for r in records
            )
        text = json.dumps(report, indent=2, allow_nan=False)
        args.out.write_text(text + "\n", encoding="utf-8")
        return text

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(limit):
        conversation = task[i]
        ids, mask = tokenizer.render_conversation(conversation, max_tokens=model.rotary_seq_len + 1)
        x = torch.tensor([ids[:-1]], device=device)
        y = torch.tensor([[token if supervised else -1 for token, supervised in zip(ids[1:], mask[1:])]], device=device)
        with autocast:
            gold_loss = per_example_loss(model(x, y, loss_reduction="none"), y).item()
        record = {"index": i, "gold_loss": gold_loss, "n_correct": None, "mean_completion_length": None}
        if not args.skip_generation:
            prompt = tokenizer.render_for_completion(conversation)
            start = time.perf_counter()
            with autocast:
                results, _ = engine.generate_batch(
                    prompt, num_samples=args.num_samples, max_tokens=args.max_new_tokens,
                    temperature=args.temperature, top_k=args.top_k or None, seed=args.seed + i,
                )
            synchronize()
            generation_seconds += time.perf_counter() - start
            completions = [result[len(prompt):] for result in results]
            length = sum(map(len, completions))
            generated_tokens += length
            record["mean_completion_length"] = length / args.num_samples
            n_correct = 0
            for tokens in completions:
                text = tokenizer.decode(tokens)
                if printed < 2:
                    print(f"Problem {i}, sample {printed + 1}: {text!r} (gold loss {gold_loss:.6f})", flush=True)
                    printed += 1
                n_correct += task.evaluate(conversation, text)
            record["n_correct"] = n_correct
        records.append(record)
        if len(records) % 50 == 0 and len(records) < limit:
            save()
            print(f"Wrote {len(records)}/{limit} problems to {args.out}", flush=True)
    print(save())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("base", "sft"), default="base")
    parser.add_argument("--model-tag")
    parser.add_argument("--step", type=int)
    parser.add_argument("--max-problems", type=int)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0, help="0 disables top-k sampling")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()
    if args.max_problems is not None and args.max_problems < 1:
        parser.error("--max-problems must be positive")
    if args.num_samples < 1 or args.max_new_tokens < 1:
        parser.error("--num-samples and --max-new-tokens must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0 or args.top_k < 0:
        parser.error("--temperature and --top-k must be nonnegative")
    evaluate(args)


if __name__ == "__main__":
    main()
