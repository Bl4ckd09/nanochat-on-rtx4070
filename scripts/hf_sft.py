"""Full fine-tune a Hugging Face causal LM on GSM8K train."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.tail_filter import normalize_token_gradients, per_example_loss, tail_loss_sum
from scripts.hf_gsm8k_eval import build_prompt, strip_annotations


def encode_row(tokenizer, question, answer, max_len):
    prompt_ids = list(tokenizer(build_prompt(question, []), add_special_tokens=False)["input_ids"])
    target_ids = list(tokenizer(" " + strip_annotations(answer) + tokenizer.eos_token, add_special_tokens=False)["input_ids"])
    ids = prompt_ids + target_ids
    if len(ids) > max_len:
        raise ValueError(f"encoded row length {len(ids)} exceeds max_len {max_len}")
    labels = [-1] * (len(prompt_ids) - 1) + target_ids
    return ids, labels


def collate(rows, pad_id):
    inputs = [ids[:-1] for ids, _ in rows]
    labels = [lab for _, lab in rows]
    width = max(len(x) for x in inputs)
    x, y, mask = [], [], []
    for xi, yi in zip(inputs, labels):
        pad = width - len(xi)
        x.append(list(xi) + [pad_id] * pad)
        y.append(list(yi) + [-1] * pad)
        mask.append([1] * len(xi) + [0] * pad)
    return (
        torch.tensor(x, dtype=torch.long),
        torch.tensor(y, dtype=torch.long),
        torch.tensor(mask, dtype=torch.long),
    )


def epoch_order(n, seed, epoch):
    order = list(range(n))
    random.Random(seed + epoch * 1_000_003).shuffle(order)
    return order


def iter_batches(n, batch_size, seed):
    epoch = 0
    while True:
        order = epoch_order(n, seed, epoch)
        for start in range(0, n, batch_size):
            yield order[start:start + batch_size]
        epoch += 1


def lr_at(step, steps, base_lr, warmup_ratio):
    warmup = steps * warmup_ratio
    if warmup <= 0 or step >= warmup:
        return base_lr
    return base_lr * (step / warmup)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--revision", default="8faed761d45a263340a0528343f099c05c9a4323")
    parser.add_argument("--steps", type=int, default=934)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tail-filter", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--data", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.grad_accum < 1:
        parser.error("--grad-accum must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.warmup_ratio) or not 0 <= args.warmup_ratio <= 1:
        parser.error("--warmup-ratio must be in [0, 1]")
    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        parser.error("--max-grad-norm must be finite and positive")
    if args.max_len < 2:
        parser.error("--max-len must be at least 2")
    if not 0 <= args.tail_filter < 1:
        parser.error("--tail-filter must be in [0, 1)")
    return args


def supervised_token_losses(model, x, y, mask):
    hidden = model.model(input_ids=x, attention_mask=mask).last_hidden_state
    supervised = y != -1
    logits = model.lm_head(hidden[supervised])
    token_ce = F.cross_entropy(logits.float(), y[supervised], reduction="none")
    losses = torch.zeros(y.shape, dtype=token_ce.dtype, device=y.device)
    return losses.masked_scatter(supervised, token_ce)


def _measure_l0(model, encoded, batch_size, pad_id, device, autocast):
    l0 = torch.zeros(len(encoded), device=device)
    model.eval()
    with torch.no_grad(), autocast:
        for start in range(0, len(encoded), batch_size):
            indices = list(range(start, min(start + batch_size, len(encoded))))
            x, y, mask = collate([encoded[i] for i in indices], pad_id)
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            l0[indices] = per_example_loss(supervised_token_losses(model, x, y, mask), y)
    model.train()
    return l0


def _optimizer_step(model, optimizer, encoded, index_batches, l0, pad_id, device, autocast, fraction, drops, max_grad_norm):
    optimizer.zero_grad(set_to_none=True)
    n_micro = len(index_batches)
    totals = torch.zeros(2, device=device)
    seen = 0
    for indices in index_batches:
        x, y, mask = collate([encoded[i] for i in indices], pad_id)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        baseline = l0[torch.tensor(indices, device=device, dtype=torch.long)]
        with autocast:
            token_losses = supervised_token_losses(model, x, y, mask)
            loss, tokens, keep = tail_loss_sum(token_losses, y, baseline, fraction)
        (loss / n_micro).backward()
        totals += torch.stack((loss.detach(), tokens))
        seen += len(indices)
        if fraction:
            drops[indices] += (~keep).to(dtype=torch.long).cpu()
    total, count = totals.tolist()
    if normalize_token_gradients(model.parameters(), count, n_micro):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    return total / max(count, 1), seen


def _longest_batches(encoded, batch_size, grad_accum):
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]), reverse=True)
    chosen = order[: max(1, batch_size * grad_accum)]
    batches = [chosen[start:start + batch_size] for start in range(0, len(chosen), batch_size)]
    while len(batches) < grad_accum:
        batches.append(batches[-1])
    return batches[:grad_accum]


def load_data(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "question" not in row or "answer" not in row:
                raise KeyError(f"{path}:{line_no} missing question or answer")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def train(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tasks.gsm8k import GSM8K

    started = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()
    autocast = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float32, attn_implementation="sdpa",
    )
    model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    rows = load_data(args.data) if args.data is not None else GSM8K("main", "train").ds
    encoded, skipped_long = [], 0
    for row in rows:
        try:
            encoded.append(encode_row(tokenizer, row["question"], row["answer"], args.max_len))
        except ValueError:
            if args.data is None:
                raise
            skipped_long += 1
    if args.data is not None:
        print(f"skipped_long {skipped_long}", flush=True)
        if not encoded:
            raise ValueError(f"{args.data} has no rows within max_len {args.max_len}")
    n = len(encoded)
    l0 = torch.zeros(n, device=device)
    if args.tail_filter > 0:
        l0 = _measure_l0(model, encoded, args.batch_size, pad_id, device, autocast)
    drops = torch.zeros(n, dtype=torch.long)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=device.type == "cuda",
    )

    def set_lr(step):
        lr = lr_at(step, args.steps, args.lr, args.warmup_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        return lr

    if args.probe:
        long_batches = _longest_batches(encoded, args.batch_size, args.grad_accum)
        for step in range(3):
            set_lr(step)
            _optimizer_step(
                model, optimizer, encoded, long_batches, l0, pad_id, device, autocast,
                args.tail_filter, drops, args.max_grad_norm,
            )
        batches = iter_batches(n, args.batch_size, args.seed)
        times = []
        for step in range(20):
            set_lr(step)
            micro = [next(batches) for _ in range(args.grad_accum)]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _optimizer_step(
                model, optimizer, encoded, micro, l0, pad_id, device, autocast,
                args.tail_filter, drops, args.max_grad_norm,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0
        mean_s = sum(times) / len(times)
        print(f"peak_memory_gb {peak:.3f}", flush=True)
        print(f"mean_seconds_per_step {mean_s:.3f}", flush=True)
        print(f"projected_minutes {mean_s * args.steps / 60:.2f}", flush=True)
        return

    batches = iter_batches(n, args.batch_size, args.seed)
    loss_curve = []
    examples_seen = 0
    train_started = time.perf_counter()
    last_loss = last_lr = 0.0
    for step in range(args.steps):
        last_lr = set_lr(step)
        micro = [next(batches) for _ in range(args.grad_accum)]
        last_loss, seen = _optimizer_step(
            model, optimizer, encoded, micro, l0, pad_id, device, autocast,
            args.tail_filter, drops, args.max_grad_norm,
        )
        examples_seen += seen
        loss_curve.append([step + 1, last_loss])
        done = step + 1
        if done % 20 == 0 or done == args.steps:
            elapsed = time.perf_counter() - train_started
            print(f"step {done} loss {last_loss:.6f} lr {last_lr:.3e} elapsed {elapsed:.1f}s", flush=True)
    seconds_train = time.perf_counter() - train_started

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.to(dtype=torch.bfloat16)
    model.save_pretrained(args.out_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.out_dir)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0
    stats = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "steps": args.steps,
        "seconds_train": seconds_train,
        "seconds_total": time.perf_counter() - started,
        "examples_seen": examples_seen,
        "drop_counts": drops.tolist(),
        "l0": None if args.tail_filter == 0 else l0.detach().cpu().tolist(),
        "loss_curve": loss_curve,
        "peak_memory_gb": peak,
    }
    if args.data is not None:
        stats["data"] = str(args.data)
        stats["data_rows"] = len(rows)
        stats["skipped_long"] = skipped_long
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
