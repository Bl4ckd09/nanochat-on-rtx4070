"""Compare matched TailSFT runs with a paired bootstrap over problems."""

import argparse
import json
import math
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory


ARMS = {
    "f0": "plain", "f0.25": "filtered", "r0.25": "random", "fixed0.25": "fixed",
    "f0.125": "light", "late0.25": "late", "bal0.25": "balanced", "rlong0.25": "longer",
}
METRICS = ("pass@1", "pass@16", "gold loss mean")


def read_run(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        n = data["num_samples"]
        if type(n) is not int or n != 16:
            raise ValueError(f"pass@16 as any-correct requires num_samples=16, got {n!r}")
        problems = {}
        for row in data["problems"]:
            index, correct, loss = row["index"], row["n_correct"], row["gold_loss"]
            if type(index) is not int or index < 0 or index in problems:
                raise ValueError(f"invalid or duplicate problem index {index!r}")
            if type(correct) is not int or not 0 <= correct <= n:
                raise ValueError(f"invalid n_correct for problem {index}: {correct!r}")
            if type(loss) not in (int, float) or not math.isfinite(loss):
                raise ValueError(f"invalid gold_loss for problem {index}: {loss!r}")
            problems[index] = (correct / n, float(correct > 0), loss)
        if not problems:
            raise ValueError("no problems")
        return problems
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def load_runs(directory, baseline="f0", treatment="f0.25"):
    if baseline == treatment:
        raise ValueError("baseline and treatment must be different arms")
    baseline, treatment = ARMS[baseline], ARMS[treatment]
    runs = {baseline: {}, treatment: {}}
    indices = None
    for path in sorted(directory.iterdir()):
        match = re.fullmatch(r"(?:f(\d+(?:\.\d+)?)|((?:r|fixed|late|bal|rlong)0\.25))-s(-?\d+)\.json", path.name)
        if not match:
            continue
        arm_key = match[2] or "f" + str(float(match[1])).removesuffix(".0")
        if arm_key not in ARMS:
            raise ValueError(f"{path.name}: expected fraction 0, 0.125, or 0.25")
        arm = ARMS[arm_key]
        if arm not in runs:
            continue
        seed = int(match[3])
        if seed in runs[arm]:
            raise ValueError(f"{path.name}: duplicate seed {seed} for {arm}")
        problems = read_run(path)
        if indices is None:
            indices = problems.keys()
        elif problems.keys() != indices:
            missing = sorted(indices - problems.keys())
            extra = sorted(problems.keys() - indices)
            raise ValueError(f"{path.name}: mismatched problem indices (missing {missing[:5]}, extra {extra[:5]})")
        runs[arm][seed] = problems
    first, second = runs.values()
    if not first or first.keys() != second.keys():
        raise ValueError(f"expected the same nonempty seed set in both arms ({baseline} {sorted(first)}, {treatment} {sorted(second)})")
    return runs, sorted(indices)


def mean(values):
    return math.fsum(values) / len(values)


def percentile(ordered, q):
    rank = (len(ordered) - 1) * q
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def bootstrap(deltas):
    choices = random.Random(0).choices
    n = len(deltas)
    means = sorted(math.fsum(choices(deltas, k=n)) / n for _ in range(10_000))
    return mean(deltas), percentile(means, 0.025), percentile(means, 0.975)


def compare(runs, indices):
    first, second = runs.values()
    seeds = sorted(first)
    baseline, treatment = ([arm[seed] for seed in seeds] for arm in (first, second))
    deltas = [[], [], []]
    baseline_loss = []
    for index in indices:
        b = tuple(map(mean, zip(*(run[index] for run in baseline))))
        t = tuple(map(mean, zip(*(run[index] for run in treatment))))
        for values, before, after in zip(deltas, b, t):
            values.append(after - before)
        baseline_loss.append(b[2])
    hardest = sorted(range(len(indices)), key=baseline_loss.__getitem__, reverse=True)[:math.ceil(len(indices) / 10)]
    results = {metric: bootstrap(values) for metric, values in zip(METRICS, deltas)}
    results["gold loss hardest 10% (biased by selection)"] = bootstrap([deltas[2][i] for i in hardest])
    seed_deltas = {
        seed: mean([t[i][1] - b[i][1] for i in indices])
        for seed, b, t in zip(seeds, baseline, treatment)
    }
    _, lo, hi = results["pass@16"]
    if lo > 0 and all(delta > 0 for delta in seed_deltas.values()):
        verdict = "gain"
    elif hi < 0 and all(delta < 0 for delta in seed_deltas.values()):
        verdict = "loss"
    else:
        verdict = "no clear difference"
    return results, seed_deltas, verdict


def report(runs, indices):
    print(f"{'arm':<9} {'seed':>6} {'pass@1':>8} {'pass@16':>8} {'gold loss mean':>14} {'p90':>10} {'p95':>10}")

    def row(arm, seed, metrics):
        p1, p16, loss, p90, p95 = metrics
        print(f"{arm:<9} {seed:>6} {p1:>8.2%} {p16:>8.2%} {loss:>14.6f} {p90:>10.6f} {p95:>10.6f}")

    for arm, run_by_seed in runs.items():
        summaries = []
        for seed, problems in sorted(run_by_seed.items()):
            p1, p16, loss = zip(*problems.values())
            ordered = sorted(loss)
            summary = (mean(p1), mean(p16), mean(loss), percentile(ordered, 0.90), percentile(ordered, 0.95))
            summaries.append(summary)
            row(arm, seed, summary)
        row(arm, "mean", tuple(map(mean, zip(*summaries))))

    results, seed_deltas, verdict = compare(runs, indices)
    baseline, treatment = runs
    print(f"\n{treatment.capitalize()} minus {baseline} (95% paired problem bootstrap CI, 10000 resamples, seed 0)")
    for metric, (delta, lo, hi) in results.items():
        label = "primary " if metric == "pass@16" else ""
        print(f"{label}{metric}: {delta:+.6f} [{lo:+.6f}, {hi:+.6f}]")
    print("\nPer-seed pass@16 differences (bootstrap does not cover training seed variance)")
    for seed, delta in seed_deltas.items():
        print(f"seed {seed}: {delta:+.6f}")
    print(f"\nVerdict: {verdict}")


def self_test():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)

        def save(arm, seed, correct, offset=0):
            problems = [{"index": i + offset, "n_correct": c, "gold_loss": i / 10}
                        for i, c in enumerate(correct)]
            (directory / f"{arm}-s{seed}.json").write_text(
                json.dumps({"num_samples": 16, "problems": problems}), encoding="utf-8"
            )

        for seed in (42, 43):
            save("f0", seed, [0] * 10 + [2] * 10)
        save("r0.25", 42, [0], offset=1)
        save("fixed0.25", 42, [0], offset=1)
        save("f0.125", 42, [0], offset=1)
        save("late0.25", 42, [0], offset=1)
        save("bal0.25", 42, [0], offset=1)
        save("rlong0.25", 42, [0], offset=1)
        for correct, expected, delta in (([1] * 20, "gain", 0.5), ([0] * 20, "loss", -0.5),
                                         ([0] * 10 + [2] * 10, "no clear difference", 0.0)):
            for seed in (42, 43):
                save("f0.25", seed, correct)
            results, seed_deltas, verdict = compare(*load_runs(directory))
            assert verdict == expected, (expected, verdict)
            assert results["pass@16"][0] == delta, results["pass@16"]
            assert seed_deltas == {42: delta, 43: delta}, seed_deltas
            if delta == 0:
                assert results["pass@16"] == (0, 0, 0), results["pass@16"]
        save("f0.25", 43, [0] * 20, offset=1)
        try:
            load_runs(directory)
        except ValueError as exc:
            assert "mismatched problem indices" in str(exc), exc
        else:
            raise AssertionError("mismatched problem indices accepted")
        for seed in (42, 43):
            save("r0.25", seed, [1] * 20)
            save("fixed0.25", seed, [0] * 20)
            save("f0.125", seed, [1] * 20)
            save("late0.25", seed, [0] * 20)
            save("bal0.25", seed, [1] * 20)
            save("rlong0.25", seed, [0] * 20)
        for baseline, treatment, delta, verdict in (
            ("f0", "r0.25", 0.5, "gain"),
            ("r0.25", "f0", -0.5, "loss"),
            ("f0", "fixed0.25", -0.5, "loss"),
            ("fixed0.25", "f0", 0.5, "gain"),
            ("f0", "f0.125", 0.5, "gain"),
            ("f0.125", "f0", -0.5, "loss"),
            ("f0", "late0.25", -0.5, "loss"),
            ("late0.25", "f0", 0.5, "gain"),
            ("rlong0.25", "bal0.25", 1.0, "gain"),
            ("bal0.25", "rlong0.25", -1.0, "loss"),
        ):
            runs, indices = load_runs(directory, baseline, treatment)
            assert tuple(runs) == (ARMS[baseline], ARMS[treatment])
            results, seed_deltas, actual = compare(runs, indices)
            assert actual == verdict, (verdict, actual)
            assert results["pass@16"][0] == delta, results["pass@16"]
            assert seed_deltas == {42: delta, 43: delta}, seed_deltas
        save("f0.5", 42, [0] * 20)
        try:
            load_runs(directory, "f0", "late0.25")
        except ValueError as exc:
            assert "f0.5-s42.json: expected fraction 0, 0.125, or 0.25" in str(exc), exc
        else:
            raise AssertionError("unknown fraction accepted")
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("directory", metavar="DIR", type=Path, nargs="?")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--baseline", choices=ARMS, default="f0")
    parser.add_argument("--treatment", choices=ARMS, default="f0.25")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            report(*load_runs(args.directory, args.baseline, args.treatment))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
