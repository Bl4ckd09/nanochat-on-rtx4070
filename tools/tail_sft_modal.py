"""Run a base evaluation or a bounded TailSFT pilot on one Modal L4."""

import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import modal


app = modal.App("nanochat-tail-sft")
repo = Path(__file__).resolve().parents[1]
base_dir = Path("/out/nanochat")
base_tag = "d24_asp48_track"
base_step = 820230
out = modal.Volume.from_name("nanochat-tailsft", create_if_missing=True)
cache = modal.Volume.from_name("nanochat-cache").read_only()
volumes = {"/cache": cache, "/out": out}
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.9.1", "datasets==5.0.1", "tiktoken==0.11.0", "tokenizers==0.23.3", "rustbpe==0.1.0", "regex==2026.12.19",
        "wandb==0.21.3", "filelock==3.19.1", "psutil==7.1.0", "scipy==1.16.3", "tabulate==0.9.0", "zstandard==0.25.0", "requests==2.33.0",
    )
    .env({"NANOCHAT_BASE_DIR": str(base_dir), "HF_HOME": "/out/hf", "TORCH_COMPILE_DISABLE": "1"})
    .workdir("/root/nanochat-tail-sft")
)
for directory in ("nanochat", "scripts", "tasks"):
    image = image.add_local_dir(repo / directory, remote_path=f"/root/nanochat-tail-sft/{directory}")


def link_cache():
    base_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "base_checkpoints": Path("/cache/nanochat/base_checkpoints"),
        # Rebuilt the original d24 tokenizer from the first 500M characters of the shuffled data. The later cache retrain does not match the model.
        "tokenizer": Path("/out/tok/l_500M"),
    }
    for directory, source in sources.items():
        link = base_dir / directory
        if not link.is_symlink() or link.readlink() != source:
            if directory == "tokenizer" and link.is_symlink():
                link.unlink()
            link.symlink_to(source, target_is_directory=True)


def run_module(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def run_eval(source, model_tag, step, problems, seed, path):
    run_module(
        "scripts.tail_eval", "--source", source, "--model-tag", model_tag, "--step", step,
        "--max-problems", problems, "--seed", seed, "--out", path,
    )
    out.commit()


@app.function(image=image, gpu="L4", volumes=volumes, timeout=1800)
def check_remote():
    link_cache()
    run_eval("base", base_tag, base_step, 50, 42, f"/out/base-eval-{uuid4().hex[:8]}.json")


@app.function(image=image, gpu="L4", volumes=volumes, timeout=10800)
def pilot_remote(fraction: float, seed: int, steps: int, eval_problems: int, mode: str = "margin", tail_start: int = 0):
    link_cache()
    if mode == "balanced":
        arm = "bal"
    else:
        arm = "late" if tail_start > 0 else {"random": "r", "fixed": "fixed"}.get(mode, "f")
    tag = f"tail-{arm}{fraction:g}-seed{seed}-steps{steps}-{uuid4().hex[:8]}"
    run_module(
        "scripts.chat_sft",
        "--model-source", "base", "--model-tag", base_tag, "--model-step", base_step,
        "--output-tag", tag, "--num-iterations", steps, "--seed", seed, "--tail-filter", fraction,
        "--tail-mode", mode, "--tail-start-step", tail_start,
        "--adamw-only", "--optimizer", "default", "--weight-decay", 0.1,
        "--init-lr-frac", 0.05, "--warmup-ratio", 0.2, "--warmdown-ratio", 0.3,
        "--max-seq-len", 512, "--device-batch-size", 16, "--total-batch-size", 16384,
        "--dataset-preset", "gsm8k", "--no-pack", "--freeze-layers", 20, "--freeze-embeddings",
        "--freeze-scalars", "--gradient-checkpoint", "--max-grad-norm", 1.0,
        "--no-save-optimizer", "--eval-every", -1, "--eval-tokens", 65536,
    )
    out.commit()
    run_eval("sft", tag, steps, eval_problems, seed, base_dir / "chatsft_checkpoints" / tag / "tail_eval.json")


@app.local_entrypoint()
def check():
    check_remote.remote()


@app.local_entrypoint()
def pilot(fraction: float, steps: int, seed: int = 42, eval_problems: int = 50):
    if not 0 <= fraction < 1 or steps < 1 or eval_problems < 1:
        raise ValueError("Require fraction in [0, 1) and positive steps and eval-problems")
    pilot_remote.remote(fraction, seed, steps, eval_problems)


@app.local_entrypoint()
def compare(steps: int = 934, eval_problems: int = 1319):
    for fraction in (0.0, 0.25):
        for seed in (42, 43, 44):
            call = pilot_remote.spawn(fraction, seed, steps, eval_problems)
            print(f"fraction={fraction:g} seed={seed} object_id={call.object_id}", flush=True)


def spawn_control(mode, steps, eval_problems):
    for seed in (42, 43, 44):
        call = pilot_remote.spawn(0.25, seed, steps, eval_problems, mode=mode)
        print(f"fraction=0.25 seed={seed} object_id={call.object_id}", flush=True)


@app.local_entrypoint()
def control(steps: int = 934, eval_problems: int = 1319):
    spawn_control("random", steps, eval_problems)


@app.local_entrypoint()
def fixed(steps: int = 934, eval_problems: int = 1319):
    spawn_control("fixed", steps, eval_problems)


@app.local_entrypoint()
def gentle(steps: int = 934, eval_problems: int = 1319):
    # Epoch 4 starts at step 3 * 468 // 2 = 702 (468 micro-batches of 16 per epoch, 2 per step).
    for fraction, tail_start in ((0.125, 0), (0.25, 702)):
        for seed in (42, 43, 44):
            call = pilot_remote.spawn(fraction, seed, steps, eval_problems, tail_start=tail_start)
            print(f"fraction={fraction:g} seed={seed} object_id={call.object_id}", flush=True)


@app.local_entrypoint()
def more_seeds(steps: int = 934, eval_problems: int = 1319):
    for fraction, mode in ((0.0, "margin"), (0.25, "random")):
        for seed in (45, 46, 47):
            call = pilot_remote.spawn(fraction, seed, steps, eval_problems, mode=mode)
            print(f"fraction={fraction:g} seed={seed} object_id={call.object_id}", flush=True)


@app.local_entrypoint()
def causes(eval_problems: int = 1319):
    # 1245 rounds up 934 / 0.75 to match plain SFT's kept example count.
    for mode, steps in (("balanced", 934), ("random", 1245)):
        for seed in (42, 43, 44):
            call = pilot_remote.spawn(0.25, seed, steps, eval_problems, mode=mode)
            print(f"fraction=0.25 mode={mode} seed={seed} steps={steps} object_id={call.object_id}", flush=True)
