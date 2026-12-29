import sys
from types import SimpleNamespace

import pytest

from scripts.hf_grpo import answer_reward, build_dataset_rows, gsm8k_reward, parse_args, train
from scripts.hf_gsm8k_eval import STOP_STRINGS


@pytest.mark.parametrize(("text", "reference", "expected"), [
    ("The total is 18.\n#### 18", "18", 1.0),
    ("#### 18\nActually, it is 19.", "18", 0.0),
    ("#### 17\n#### 18", "18", 0.0),
    ("The total is 18.", "18", 0.0),
    ("#### 1,234", "1234", 1.0),
    ("#### 18.", "18", 1.0),
    ("", "18", 0.0),
    ("#### " + "9" * 400, "9" * 400, 0.0),
])
def test_answer_reward(text, reference, expected):
    assert answer_reward(text, reference) == expected


def test_gsm8k_reward():
    rewards = gsm8k_reward(["#### 3", "#### 4", "#### 5"], ["3", "3", "5"], prompts=["question"] * 3)
    assert rewards == [1.0, 0.0, 1.0]
    assert all(isinstance(reward, float) for reward in rewards)


def test_build_dataset_rows():
    row, = build_dataset_rows([{"question": "How many books?", "answer": "Add two stacks.\n#### 18"}])
    assert row["prompt"].endswith("Question: How many books?\nAnswer:")
    assert "Add two stacks." not in row["prompt"]
    assert "#### 18" not in row["prompt"]
    assert row["reference"] == "18"


@pytest.mark.parametrize(("extra", "error"), [
    (["--micro-batch", "15"], "must be divisible by --micro-batch"),
    (["--num-generations", "1"], "--num-generations must be at least 2"),
    (["--steps", "0"], "--steps must be positive"),
])
def test_parse_args_rejects_invalid_batches(extra, error, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--model", "model", "--steps", "1", "--out-dir", "out", *extra])
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_train_passes_stop_strings_to_grpo_config(monkeypatch, tmp_path):
    config = {}

    def fake_trainer(args, **kwargs):
        config.update(args)
        raise RuntimeError("config captured")

    fakes = {
        "torch": SimpleNamespace(float32="float32"),
        "datasets": SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
        "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: None)),
        "trl": SimpleNamespace(GRPOConfig=dict, GRPOTrainer=fake_trainer),
        "tasks.gsm8k": SimpleNamespace(GSM8K=lambda *a: SimpleNamespace(ds=[])),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)

    args = parse_args(["--model", "model", "--steps", "1", "--out-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match="config captured"):
        train(args)
    assert config["generation_kwargs"]["stop"] == STOP_STRINGS
