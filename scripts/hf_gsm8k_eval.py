"""Score a Hugging Face model on GSM8K test with vLLM."""

import argparse
import json
import math
import re
import time
from pathlib import Path
from statistics import mean

from tasks.gsm8k import extract_answer

ANNOTATION_RE = re.compile(r"<<[^>]*>>")
NUMBER_RE = re.compile(r"-?\$?-?[0-9][0-9,]*(?:\.[0-9]+)?\.?")
ZERO_SHOT = 'Solve the problem step by step. End with the final answer on its own line as "#### <number>".\n\n'
STOP_STRINGS = ["\n\nQuestion:", "Question:"]
PASS_KS = (1, 2, 4, 8, 16)


def strip_annotations(text):
    return ANNOTATION_RE.sub("", text)


def build_prompt(question, shots):
    prefix = ZERO_SHOT if not shots else "".join(
        f"Question: {q}\nAnswer: {strip_annotations(a)}\n\n" for q, a in shots
    )
    return f"{prefix}Question: {question}\nAnswer:"


def final_answer_strict(text):
    return extract_answer(text)


def final_answer_lenient(text):
    matches = NUMBER_RE.findall(text)
    if not matches:
        return None
    cleaned = matches[-1].replace(",", "").replace("$", "").rstrip(".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def finite_or_none(pred):
    return pred if pred is not None and math.isfinite(pred) else None


def majority_answer(preds):
    votes = [p for p in preds if p is not None]
    if not votes:
        return None
    return max(dict.fromkeys(votes), key=votes.count)


def pass_at_k(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def parse_setting(parser, shots, samples, temperature):
    if shots < 0:
        parser.error("shots must be >= 0")
    if samples < 1:
        parser.error("samples must be >= 1")
    if not math.isfinite(temperature) or temperature < 0:
        parser.error("temperature must be finite and nonnegative")
    if samples > 1 and temperature == 0:
        parser.error("samples > 1 requires temperature > 0")
    return shots, samples, temperature


def parse_settings(parser, spec):
    settings = []
    for item in spec.split(","):
        parts = item.split(":")
        if len(parts) != 3:
            parser.error(f"bad setting {item!r}, expected shots:samples:temperature")
        try:
            shots, samples, temperature = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            parser.error(f"bad setting {item!r}, expected shots:samples:temperature")
        settings.append(parse_setting(parser, shots, samples, temperature))
    if not settings:
        parser.error("--settings must list at least one shots:samples:temperature triple")
    return settings


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--revision", default="8faed761d45a263340a0528343f099c05c9a4323")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-problems", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--settings")
    args = parser.parse_args(argv)
    if args.max_problems is not None and args.max_problems < 1:
        parser.error("--max-problems must be positive")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.settings is None:
        args.settings = [parse_setting(parser, args.shots, args.num_samples, args.temperature)]
    else:
        args.settings = parse_settings(parser, args.settings)
    return args


def answers_match_strict(pred, ref):
    return pred is not None and ref is not None and pred == ref


def answers_match_lenient(pred, ref):
    return pred is not None and ref is not None and pred == ref


def evaluate(args):
    from vllm import LLM, SamplingParams
    import transformers  # noqa: F401  # vLLM loads the HF tokenizer through transformers
    from tasks.gsm8k import GSM8K

    test = GSM8K("main", "test")
    train = GSM8K("main", "train")
    limit = len(test) if args.max_problems is None else min(len(test), args.max_problems)
    rows = [test.ds[i] for i in range(limit)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    local = Path(args.model).is_dir()
    llm_kw = {"model": args.model, "dtype": "bfloat16", "max_model_len": 4096, "seed": args.seed}
    if not local:
        llm_kw["revision"] = args.revision
    llm = LLM(**llm_kw)

    for shots, num_samples, temperature in args.settings:
        shot_rows = [(train.ds[i]["question"], train.ds[i]["answer"]) for i in range(shots)]
        prompts = [build_prompt(row["question"], shot_rows) for row in rows]
        sampling = SamplingParams(
            n=num_samples, temperature=temperature, max_tokens=args.max_new_tokens,
            stop=STOP_STRINGS, seed=args.seed,
        )
        started = time.perf_counter()
        outputs = llm.generate(prompts, sampling)
        seconds = time.perf_counter() - started

        records, samples, generated_tokens, truncated, no_marker = [], [], 0, 0, 0
        n_completions = limit * num_samples
        for i, (row, prompt, output) in enumerate(zip(rows, prompts, outputs)):
            ref_strict = extract_answer(row["answer"])
            ref_lenient = float(ref_strict) if ref_strict is not None else None
            n_correct = n_correct_lenient = 0
            lengths = []
            completions = []
            preds = []
            for completion in output.outputs:
                text = completion.text
                token_ids = completion.token_ids or []
                lengths.append(len(token_ids))
                generated_tokens += len(token_ids)
                truncated += completion.finish_reason == "length"
                pred_strict = final_answer_strict(text)
                no_marker += pred_strict is None
                n_correct += answers_match_strict(pred_strict, ref_strict)
                pred_lenient = final_answer_lenient(text)
                n_correct_lenient += answers_match_lenient(pred_lenient, ref_lenient)
                preds.append(finite_or_none(pred_lenient))
                completions.append(text)
            records.append({
                "index": i,
                "n_correct": n_correct,
                "n_correct_lenient": n_correct_lenient,
                "mean_completion_length": mean(lengths),
                "preds": preds,
                "majority_correct": answers_match_lenient(majority_answer(preds), ref_lenient),
            })
            if i < 5:
                samples.append({
                    "index": i,
                    "prompt": prompt,
                    "reference": row["answer"],
                    "completions": completions[:3],
                })

        report = {
            "model": args.model,
            "revision": None if local else args.revision,
            "shots": shots,
            "num_samples": num_samples,
            "temperature": temperature,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "problems_evaluated": limit,
            "seconds": seconds,
            "generated_tokens": generated_tokens,
            "generated_tokens_per_second": generated_tokens / seconds if seconds else None,
            "truncated_fraction": truncated / n_completions,
            "no_marker_fraction": no_marker / n_completions,
            "problems": records,
        }
        for k in PASS_KS:
            report[f"strict_pass@{k}"] = None if k > num_samples else mean(
                r["n_correct"] / num_samples if k == 1 else pass_at_k(num_samples, r["n_correct"], k)
                for r in records
            )
            report[f"lenient_pass@{k}"] = None if k > num_samples else mean(
                r["n_correct_lenient"] / num_samples if k == 1 else pass_at_k(num_samples, r["n_correct_lenient"], k)
                for r in records
            )
        report["lenient_majority"] = mean(r["majority_correct"] for r in records)
        stem = f"shots{shots}-n{num_samples}-t{temperature:g}"
        (args.out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (args.out_dir / f"{stem}-samples.json").write_text(json.dumps(samples, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        printed = {k: v for k, v in report.items() if k != "problems"}
        print(json.dumps(printed, indent=2, allow_nan=False), flush=True)


def main():
    evaluate(parse_args())


if __name__ == "__main__":
    main()
