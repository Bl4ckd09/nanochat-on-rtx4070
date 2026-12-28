"""Score a Hugging Face model on GSM8K with vLLM on one Modal L4."""

import os
import subprocess
import sys
from pathlib import Path

import modal


app = modal.App("hf-gsm8k-eval")
repo = Path(__file__).resolve().parents[1]
out = modal.Volume.from_name("nanochat-tailsft")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.36.0", "datasets==5.2.0")
    .env({"HF_HOME": "/out/hf"})
    .workdir("/root/nanochat-tail-sft")
)
for directory in ("nanochat", "scripts", "tasks"):
    image = image.add_local_dir(repo / directory, remote_path=f"/root/nanochat-tail-sft/{directory}")


@app.function(image=image, gpu="L4", volumes={"/out": out}, timeout=3000, retries=0)
def eval_remote(settings: str, max_problems: int, label: str, model: str = "", seed: int = 42):
    cmd = [
        sys.executable, "-u", "-m", "scripts.hf_gsm8k_eval",
        "--settings", settings, "--out-dir", f"/out/hf_eval/{label}", "--seed", str(seed),
    ]
    if max_problems:
        cmd.extend(["--max-problems", str(max_problems)])
    if model:
        cmd.extend(["--model", model])
    try:
        subprocess.run(cmd, check=True)
    finally:
        out.commit()


@app.function(image=image, gpu="L40S", volumes={"/out": out}, timeout=2700, retries=0)
def train_remote(label: str, seed: int, steps: int, tail_filter: float, probe: bool, data: str = ""):
    out.reload()
    dest = Path(f"/out/hf_sft/{label}")
    if (dest / "config.json").exists():
        raise FileExistsError(f"{dest} already holds config.json")
    cmd = [
        sys.executable, "-u", "-m", "scripts.hf_sft",
        "--out-dir", str(dest), "--seed", str(seed), "--steps", str(steps),
        "--tail-filter", str(tail_filter),
    ]
    if probe:
        cmd.append("--probe")
    if data:
        cmd.extend(["--data", data])
    env = os.environ.copy()
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    try:
        subprocess.run(cmd, check=True, env=env)
    finally:
        out.commit()


@app.function(image=image, gpu="L40S", volumes={"/out": out}, timeout=2700, retries=0)
def self_data_remote(label: str, max_problems: int, num_samples: int, model: str = ""):
    out.reload()
    cmd = [
        sys.executable, "-u", "-m", "scripts.hf_self_data",
        "--out-dir", f"/out/hf_data/{label}", "--num-samples", str(num_samples),
    ]
    if max_problems:
        cmd.extend(["--max-problems", str(max_problems)])
    if model:
        cmd.extend(["--model", model])
    try:
        subprocess.run(cmd, check=True)
    finally:
        out.commit()


@app.local_entrypoint()
def main(label: str, settings: str = "4:1:0,4:16:1,0:16:1", max_problems: int = 0, model: str = "", seeds: str = "42"):
    seed_values = [int(part) for part in seeds.split(",") if part.strip()]
    if not seed_values:
        raise ValueError("seeds must contain at least one integer")
    jobs = []
    for seed in seed_values:
        dest = label if seed_values == [42] else f"{label}-s{seed}"
        jobs.append((settings, max_problems, dest, model, seed))
    if len(jobs) == 1:
        eval_remote.remote(*jobs[0])
        return
    calls = [eval_remote.spawn(*job) for job in jobs]
    for call in calls:
        call.get()


@app.local_entrypoint()
def train(label: str, seed: int = 42, steps: int = 934, tail_filter: float = 0.0, probe: bool = False, data: str = ""):
    train_remote.remote(label, seed, steps, tail_filter, probe, data)


@app.local_entrypoint()
def self_data(label: str, max_problems: int = 0, num_samples: int = 16, model: str = ""):
    self_data_remote.remote(label, max_problems, num_samples, model)
