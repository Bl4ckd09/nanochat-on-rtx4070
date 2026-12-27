import math

import pytest
import torch
import torch.nn.functional as F

from scripts.hf_gsm8k_eval import build_prompt, strip_annotations
from scripts.hf_sft import (
    batch_loss,
    collate,
    encode_row,
    epoch_order,
    iter_batches,
    load_data,
    lr_at,
    parse_args,
)


class TinyTokenizer:
    eos_token = "<eos>"
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        ids = []
        i = 0
        while i < len(text):
            if text.startswith(self.eos_token, i):
                ids.append(self.eos_token_id)
                i += len(self.eos_token)
            else:
                ids.append(3 + (ord(text[i]) % 40))
                i += 1
        return {"input_ids": ids}


def test_encode_row_masks_prompt_and_supervises_target_eos():
    tok = TinyTokenizer()
    question = "What is 2+2?"
    answer = "2+2 = <<2+2=4>>4\n#### 4"
    ids, labels = encode_row(tok, question, answer, max_len=1024)
    prompt_ids = tok(build_prompt(question, []))["input_ids"]
    target_ids = tok(" " + strip_annotations(answer) + tok.eos_token)["input_ids"]
    assert ids == prompt_ids + target_ids
    assert len(labels) == len(ids) - 1
    assert labels[: len(prompt_ids) - 1] == [-1] * (len(prompt_ids) - 1)
    assert labels[len(prompt_ids) - 1 :] == target_ids
    assert labels[-1] == tok.eos_token_id
    assert "<<" not in strip_annotations(answer)
    rebuilt = tok(" " + strip_annotations(answer) + tok.eos_token)["input_ids"]
    assert rebuilt == target_ids
    dirty = tok(" " + answer + tok.eos_token)["input_ids"]
    assert dirty != target_ids


def test_encode_row_raises_when_too_long():
    tok = TinyTokenizer()
    with pytest.raises(ValueError):
        encode_row(tok, "What is 2+2?", "4\n#### 4", max_len=4)


def test_collate_right_pads_and_masks():
    rows = [([1, 2, 3, 4], [-1, 3, 4]), ([5, 6], [6])]
    x, y, mask = collate(rows, pad_id=0)
    assert x.tolist() == [[1, 2, 3], [5, 0, 0]]
    assert y.tolist() == [[-1, 3, 4], [6, -1, -1]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_batch_iterator_covers_each_epoch_and_reshuffles():
    n, batch_size = 10, 3
    first = iter_batches(n, batch_size, 42)
    epoch0 = [next(first) for _ in range(math.ceil(n / batch_size))]
    flat0 = [i for batch in epoch0 for i in batch]
    assert sorted(flat0) == list(range(n))
    assert len(epoch0[-1]) == 1
    epoch1 = [next(first) for _ in range(math.ceil(n / batch_size))]
    flat1 = [i for batch in epoch1 for i in batch]
    assert sorted(flat1) == list(range(n))
    assert flat0 != flat1
    other = iter_batches(n, batch_size, 43)
    flat_other = [i for _ in range(math.ceil(n / batch_size)) for i in next(other)]
    assert flat_other != flat0
    assert epoch_order(n, 42, 0) != epoch_order(n, 42, 1)
    assert epoch_order(n, 42, 0) != epoch_order(n, 43, 0)


def test_lr_at_warmup_and_constant():
    assert lr_at(0, 100, 2e-5, 0.1) == 0.0
    assert lr_at(10, 100, 2e-5, 0.1) == pytest.approx(2e-5)
    assert lr_at(11, 100, 2e-5, 0.1) == pytest.approx(2e-5)
    assert lr_at(5, 100, 2e-5, 0.1) == pytest.approx(1e-5)


def test_parse_args_rejects_bad_values(tmp_path):
    with pytest.raises(SystemExit):
        parse_args([])
    with pytest.raises(SystemExit):
        parse_args(["--out-dir", str(tmp_path), "--tail-filter", "1"])
    with pytest.raises(SystemExit):
        parse_args(["--out-dir", str(tmp_path), "--tail-filter", "-0.1"])
    with pytest.raises(SystemExit):
        parse_args(["--out-dir", str(tmp_path), "--steps", "0"])
    args = parse_args(["--out-dir", str(tmp_path)])
    assert args.model == "Qwen/Qwen2.5-1.5B"
    assert args.batch_size == 16
    assert args.grad_accum == 2
    assert args.probe is False
    assert args.data is None


def test_load_data_reads_question_answer_jsonl(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"question": "What is 2+2?", "answer": "2+2=4\\n#### 4"}\n'
        '{"index": 1, "question": "What is 1+1?", "answer": "1+1=2\\n#### 2"}\n',
        encoding="utf-8",
    )
    rows = load_data(path)
    assert len(rows) == 2
    assert rows[0]["question"] == "What is 2+2?"
    assert rows[1]["answer"].endswith("#### 2")
    args = parse_args(["--out-dir", str(tmp_path), "--data", str(path)])
    assert args.data == path


def test_load_data_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_data(path)


def test_load_data_rejects_missing_key(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"question": "What is 2+2?"}\n', encoding="utf-8")
    with pytest.raises(KeyError):
        load_data(path)


def test_fraction_zero_loss_equals_token_mean():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 7)
    targets = torch.tensor([
        [-1, -1, 1, 2, 3],
        [-1, 4, 5, -1, -1],
        [0, 1, 2, 3, 4],
    ])
    loss, keep = batch_loss(logits, targets, torch.zeros(3), 0.0)
    token_losses = F.cross_entropy(
        logits.reshape(-1, 7), targets.reshape(-1), ignore_index=-1, reduction="none",
    ).view_as(targets)
    torch.testing.assert_close(loss, token_losses[targets != -1].mean())
    assert keep.tolist() == [True, True, True]
