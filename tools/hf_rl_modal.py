"""Train a Hugging Face model on GSM8K with GRPO on one Modal L40S."""

import os
import subprocess
import sys
from pathlib import Path

import modal


app = modal.App("hf-gsm8k-rl")
repo = Path(__file__).resolve().parents[1]
out = modal.Volume.from_name("nanochat-tailsft")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.35.0", "trl==1.21.0", "datasets==5.2.0")
    .env({"HF_HOME": "/out/hf"})
    .workdir("/root/nanochat-tail-sft")
)
for directory in ("nanochat", "scripts", "tasks"):
    image = image.add_local_dir(repo / directory, remote_path=f"/root/nanochat-tail-sft/{directory}")


@app.function(image=image, gpu="L40S", volumes={"/out": out}, timeout=3 * 3600, retries=0)
def rl_remote(label: str, model: str, steps: int, seed: int, micro_batch: int, vllm_memory: float):
    out.reload()
    dest = Path(f"/out/hf_sft/{label}")
    if (dest / "config.json").exists():
        raise FileExistsError(f"{dest} already holds config.json")
    cmd = [
        sys.executable, "-u", "-m", "scripts.hf_grpo",
        "--out-dir", str(dest), "--model", model, "--steps", str(steps),
        "--seed", str(seed), "--micro-batch", str(micro_batch), "--vllm-memory", str(vllm_memory),
    ]
    env = os.environ.copy()
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    try:
        subprocess.run(cmd, check=True, env=env)
    finally:
        out.commit()


@app.local_entrypoint()
def main(label: str, model: str, steps: int, seed: int = 42, micro_batch: int = 16, vllm_memory: float = 0.25):
    rl_remote.remote(label, model, steps, seed, micro_batch, vllm_memory)
