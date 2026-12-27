"""Score a Hugging Face model on GSM8K with vLLM on one Modal L4."""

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
def eval_remote(settings: str, max_problems: int, label: str):
    cmd = [
        sys.executable, "-u", "-m", "scripts.hf_gsm8k_eval",
        "--settings", settings, "--out-dir", f"/out/hf_eval/{label}",
    ]
    if max_problems:
        cmd.extend(["--max-problems", str(max_problems)])
    try:
        subprocess.run(cmd, check=True)
    finally:
        out.commit()


@app.local_entrypoint()
def main(label: str, settings: str = "4:1:0,4:16:1,0:16:1", max_problems: int = 0):
    eval_remote.remote(settings, max_problems, label)
