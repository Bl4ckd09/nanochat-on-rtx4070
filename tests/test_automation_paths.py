"""Test launchers with an empty home, synthetic checkpoints and stub executables."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


AUTOMATION = Path(__file__).resolve().parents[1] / "tools" / "automation"


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path.resolve() / "unrelated checkout"
    scripts = root / "tools" / "automation"
    shutil.copytree(AUTOMATION, scripts)
    env = {"HOME": str(tmp_path / "empty home"), "PATH": os.environ["PATH"]}
    return root, scripts, env


def test_launcher_paths(checkout):
    root, scripts, env = checkout
    for script in sorted(scripts.glob("*.sh")):
        subprocess.run(["bash", "-n", script], check=True)
        if script.name == "monitor_base.sh":  # takes an explicit log path only
            continue
        assert "paths.bash" in script.read_text()
        result = subprocess.run(["bash", script, "--print-paths"], cwd=root.parent,
                                env=env, text=True, capture_output=True, timeout=5, check=True)
        assert result.stdout.splitlines() == [
            str(root), str(scripts), str(root / "dev-ignore" / "automation")
        ], script.name
    assert not (root / "dev-ignore").exists()
    for path in scripts.iterdir():
        if path.suffix in {".sh", ".bash", ".py"}:
            assert "nanochat-learn" not in path.read_text(), path
            assert "/home/" not in path.read_text(), path


def test_queue_dispatches_to_sibling(checkout):
    root, scripts, env = checkout
    logs = root.parent / "run logs"
    env["NANOCHAT_NOTES_DIR"] = str(logs)
    helper = scripts / "run_chat_eval_confirm_1k.sh"
    helper.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$NANOCHAT_NOTES_DIR/args"\n')
    helper.chmod(0o755)
    subprocess.run(["bash", scripts / "queue_eval_after_pid.sh", "99999999", "demo", "7", "10"],
                   cwd=root.parent, env=env, timeout=5, check=True)
    assert (logs / "args").read_text().splitlines() == ["demo", "7", "10"]
    assert list(logs.glob("queued_eval_done_*"))


def test_chain_uses_checkout_interpreter_and_propagates_failure(checkout):
    root, scripts, env = checkout
    cache = root.parent / "checkpoint cache"
    env["NANOCHAT_BASE_DIR"] = str(cache)
    model = cache / "base_checkpoints/d18/model_020000.pt"
    model.parent.mkdir(parents=True)
    model.touch()
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\npwd\necho "$@"\nexit 17\n')
    python.chmod(0o755)
    result = subprocess.run(["bash", scripts / "chain_post_training.sh"], cwd=root.parent,
                            env=env, timeout=5)
    assert result.returncode == 17
    log, = (root / "dev-ignore/automation").glob("base-d18-eval_*.txt")
    assert log.read_text().startswith(f"{root}\n-m scripts.base_eval ")


def test_relative_log_override_is_rejected(checkout):
    root, scripts, env = checkout
    env["NANOCHAT_NOTES_DIR"] = "relative"
    result = subprocess.run(["bash", scripts / "chain_post_training.sh", "--print-paths"],
                            cwd=root.parent, env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 2
    assert "absolute path" in result.stderr


@pytest.mark.parametrize("steps", [[], ["000025", "000100", "000008"]])
def test_chain_reads_step_only_from_checkpoint_names(checkout, steps):
    root, scripts, env = checkout
    cache = root.parent / "999999 cache"
    env["NANOCHAT_BASE_DIR"] = str(cache)
    model = cache / "base_checkpoints/d18/model_020000.pt"
    model.parent.mkdir(parents=True)
    model.touch()
    sft = cache / "chatsft_checkpoints/d18_20k"
    sft.mkdir(parents=True)
    for step in [*steps, "backup9999"]:
        (sft / f"model_{step}.pt").touch()
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\necho "$@" >> calls\n')
    python.chmod(0o755)
    result = subprocess.run(["bash", scripts / "chain_post_training.sh"], cwd=root.parent,
                            env=env, timeout=5)
    evals = [line for line in (root / "calls").read_text().splitlines() if "scripts.chat_eval" in line]
    if steps:
        assert result.returncode == 0
        assert len(evals) == 3 and all(" -s 100 " in line for line in evals)
    else:
        assert result.returncode != 0 and not evals
