import math

import pytest
import torch
import torch.nn.functional as F

from nanochat.tail_filter import tail_filtered_loss
from scripts.hf_gsm8k_eval import build_prompt, strip_annotations
from scripts.hf_sft import (
    collate,
    encode_row,
    epoch_order,
    iter_batches,
    load_data,
    lr_at,
    parse_args,
    supervised_token_losses,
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
    token_losses = F.cross_entropy(
        logits.reshape(-1, 7), targets.reshape(-1), ignore_index=-1, reduction="none",
    ).view_as(targets)
    loss, keep = tail_filtered_loss(token_losses, targets, torch.zeros(3), 0.0)
    torch.testing.assert_close(loss, token_losses[targets != -1].mean())
    assert keep.tolist() == [True, True, True]


class _Hidden:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class _Backbone(torch.nn.Module):
    def __init__(self, embed):
        super().__init__()
        self.embed = embed

    def forward(self, input_ids, attention_mask=None):
        return _Hidden(self.embed(input_ids))


class _CountingHead(torch.nn.Linear):
    def __init__(self, dim, vocab):
        super().__init__(dim, vocab, bias=False)
        self.rows = []

    def forward(self, x):
        self.rows.append(int(x.shape[0]))
        return super().forward(x)


class TinyLM(torch.nn.Module):
    def __init__(self, vocab=11, dim=8):
        super().__init__()
        embed = torch.nn.Embedding(vocab, dim)
        self.model = _Backbone(embed)
        self.lm_head = _CountingHead(dim, vocab)


def _full_token_losses(model, x, y, mask):
    hidden = model.model(input_ids=x, attention_mask=mask).last_hidden_state
    logits = model.lm_head(hidden)
    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        y.reshape(-1),
        ignore_index=-1,
        reduction="none",
    ).view_as(y)


def test_supervised_token_losses_match_full_logits_and_grads():
    torch.manual_seed(0)
    x = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 0, 0, 0], [8, 9, 1, 2, 3]])
    y = torch.tensor([
        [-1, -1, 1, 2, 3],
        [-1, 4, 5, -1, -1],
        [0, 1, 2, 3, 4],
    ])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]])
    n_sup = int((y != -1).sum())
    ref = TinyLM()
    got = TinyLM()
    got.load_state_dict(ref.state_dict())
    token_got = supervised_token_losses(got, x, y, mask)
    token_ref = _full_token_losses(ref, x, y, mask)
    torch.testing.assert_close(token_got, token_ref)
    assert got.lm_head.rows == [n_sup]
    l0 = torch.tensor([0.3, 1.1, 0.7])
    for fraction in (0.0, 0.25):
        ref.zero_grad(set_to_none=True)
        got.zero_grad(set_to_none=True)
        loss_ref, keep_ref = tail_filtered_loss(_full_token_losses(ref, x, y, mask), y, l0, fraction)
        loss_got, keep_got = tail_filtered_loss(supervised_token_losses(got, x, y, mask), y, l0, fraction)
        torch.testing.assert_close(loss_got, loss_ref)
        assert keep_got.tolist() == keep_ref.tolist()
        loss_ref.backward()
        loss_got.backward()
        for p_ref, p_got in zip(ref.parameters(), got.parameters()):
            torch.testing.assert_close(p_got.grad, p_ref.grad)
    assert got.lm_head.rows == [n_sup, n_sup, n_sup]


@pytest.mark.parametrize("clip", [0.1, 100.0])
def test_update_independent_of_microbatch_partition(clip):
    from contextlib import nullcontext
    from copy import deepcopy
    from scripts.hf_sft import _optimizer_step

    torch.manual_seed(42)
    model = TinyLM()
    rows = [([1, 2, 3, 4], [2, 3, 4]), ([3, 4, 5], [-1, 5]), ([1, 2], [-1])]

    def run(batches):
        net = deepcopy(model)
        opt = torch.optim.SGD(net.parameters(), lr=1.)
        loss, seen = _optimizer_step(net, opt, rows, batches, torch.zeros(3), 0, "cpu",
                                     nullcontext(), 0., torch.zeros(3), clip)
        assert seen == 3
        return loss, list(net.parameters())

    expected, params = run([[0, 1, 2]])
    for batches in ([[0], [1, 2]], [[0], [1], [2]]):
        loss, got = run(batches)
        assert loss == pytest.approx(expected)
        for a, b in zip(params, got):
            torch.testing.assert_close(a, b)


def test_empty_step_skips_weight_decay():
    from contextlib import nullcontext
    from scripts.hf_sft import _optimizer_step

    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1., weight_decay=.5)
    loss, seen = _optimizer_step(model, opt, [([1, 2], [-1])], [[0]], torch.zeros(1), 0,
                                 "cpu", nullcontext(), 0., torch.zeros(1), 1.)
    assert (loss, seen) == (0., 1)
    assert not opt.state
