"""Sample GSM8K train solutions from a Hugging Face model and keep the correct ones."""

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.hf_gsm8k_eval import build_prompt, final_answer_lenient
from tasks.gsm8k import GSM_RE, extract_answer


def _marker_key(value):
    if value is None:
        return None
    return str(value).replace(",", "").rstrip(".,")


def clean_solution(text, finish_reason, reference):
    match = GSM_RE.search(text)
    if match:
        pred = extract_answer(text)
        if pred != reference and _marker_key(pred) != _marker_key(reference):
            return None
        working = text[:match.start()].strip()
        if len(working) < 20:
            return None
        return f"{working}\n#### {_marker_key(reference)}"
    if finish_reason != "stop":
        return None
    try:
        ref_value = float(reference)
    except (TypeError, ValueError):
        return None
    if final_answer_lenient(text) != ref_value:
        return None
    working = text.strip()
    if len(working) < 20:
        return None
    return f"{working}\n#### {_marker_key(reference)}"


def select_solutions(solutions, k, rng):
    if not solutions:
        return []
    distinct, seen = [], set()
    for solution in solutions:
        key = " ".join(solution.split())
        if key not in seen:
            seen.add(key)
            distinct.append(solution)
    rng.shuffle(distinct)
    if len(distinct) >= k:
        return distinct[:k]
    return [distinct[i % len(distinct)] for i in range(k)]


def build_rows(raw_rows, k, seed):
    rng = random.Random(seed)
    data, histogram = [], Counter()
    samples = correct = kept_marker = 0
    for row in raw_rows:
        kept, markers = [], []
        for completion in row["completions"]:
            samples += 1
            cleaned = clean_solution(completion["text"], completion["finish_reason"], row["reference"])
            if cleaned is None:
                continue
            correct += 1
            kept.append(cleaned)
            markers.append(GSM_RE.search(completion["text"]) is not None)
        histogram[len({" ".join(s.split()) for s in kept})] += 1
        if not kept:
            continue
        kept_marker += sum(markers)
        for answer in select_solutions(kept, k, rng):
            data.append({"index": row["index"], "question": row["question"], "answer": answer})
    stats = {
        "problems": len(raw_rows),
        "problems_with_solution": sum(n for count, n in histogram.items() if count),
        "samples": samples,
        "correct_fraction": None if not samples else correct / samples,
        "marker_fraction": None if not correct else kept_marker / correct,
        "distinct_histogram": {str(count): histogram[count] for count in sorted(histogram)},
        "rows": len(data),
    }
    return data, stats


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--revision", default="8faed761d45a263340a0528343f099c05c9a4323")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-problems", type=int)
    parser.add_argument("--per-problem", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=1500)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if args.num_samples > 1 and args.temperature <= 0:
        parser.error("temperature must be above 0 when num-samples > 1")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.max_problems is not None and args.max_problems < 1:
        parser.error("--max-problems must be positive")
    if args.per_problem < 1:
        parser.error("--per-problem must be positive")
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    return args


def generate(args):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from tasks.gsm8k import GSM8K

    raw_path = args.out_dir / "raw.jsonl"
    data_path = args.out_dir / "data.jsonl"
    if raw_path.exists() or data_path.exists():
        raise FileExistsError(f"{raw_path} or {data_path} already exists")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = GSM8K("main", "train")
    limit = len(train) if args.max_problems is None else min(len(train), args.max_problems)
    rows = [train.ds[i] for i in range(limit)]
    local = Path(args.model).is_dir()
    llm_kw = {"model": args.model, "dtype": "bfloat16", "max_model_len": 4096, "seed": args.seed}
    tok_kw = {}
    if not local:
        llm_kw["revision"] = args.revision
        tok_kw["revision"] = args.revision
    llm = LLM(**llm_kw)
    sampling = SamplingParams(
        n=args.num_samples, temperature=args.temperature, max_tokens=args.max_new_tokens,
        stop=["\n\nQuestion:", "Question:"], seed=args.seed,
    )

    raw_rows, generated_tokens = [], 0
    started = time.perf_counter()
    for start in range(0, limit, args.chunk):
        chunk = rows[start:start + args.chunk]
        prompts = [build_prompt(row["question"], []) for row in chunk]
        outputs = llm.generate(prompts, sampling)
        with raw_path.open("a", encoding="utf-8") as handle:
            for offset, (row, output) in enumerate(zip(chunk, outputs)):
                completions = []
                for completion in output.outputs:
                    token_ids = completion.token_ids or []
                    generated_tokens += len(token_ids)
                    completions.append({
                        "text": completion.text,
                        "finish_reason": completion.finish_reason,
                        "n_tokens": len(token_ids),
                    })
                record = {
                    "index": start + offset,
                    "question": row["question"],
                    "reference": extract_answer(row["answer"]),
                    "completions": completions,
                }
                raw_rows.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    seconds = time.perf_counter() - started

    data, stats = build_rows(raw_rows, args.per_problem, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tok_kw)
    token_counts = [
        len(tokenizer(row["answer"], add_special_tokens=False)["input_ids"]) for row in data
    ]
    stats.update({
        "mean_answer_tokens": None if not token_counts else mean(token_counts),
        "seconds": seconds,
        "tokens_per_second": generated_tokens / seconds if seconds else None,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    })
    data_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data), encoding="utf-8")
    (args.out_dir / "data_stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, allow_nan=False), flush=True)


def main():
    generate(parse_args())


if __name__ == "__main__":
    main()
