import pytest
import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.tail_filter import per_example_loss, tail_filtered_loss, tail_keep_mask
from scripts.tail_eval import pass_at_k


@pytest.mark.parametrize("generator", [None, torch.Generator().manual_seed(42)])
def test_fraction_zero_matches_cross_entropy_and_gradient(generator):
    logits = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5).div(10).requires_grad_()
    targets = torch.tensor([[0, 1, -1], [3, -1, -1]])
    flat_logits = logits.flatten(0, 1)
    token_losses = F.cross_entropy(flat_logits, targets.flatten(), ignore_index=-1, reduction="none").view_as(targets)
    loss, keep = tail_filtered_loss(token_losses, targets, torch.zeros(2), 0.0, generator=generator)
    ref = F.cross_entropy(flat_logits, targets.flatten(), ignore_index=-1)
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(torch.autograd.grad(loss, logits), torch.autograd.grad(ref, logits))
    assert keep.tolist() == [True, True]


def test_drop_smallest_margin_not_smallest_raw_loss():
    losses = torch.tensor([[4.0, 8.0], [1.0, 25.0], [3.0, 5.0]], requires_grad=True)
    targets = torch.tensor([[0, 0], [0, -1], [0, 0]])
    l0 = torch.tensor([10.0, 1.0, 2.0])
    loss, keep = tail_filtered_loss(losses, targets, l0, 0.5)
    assert keep.tolist() == [False, False, True]
    assert loss.item() == 4.0
    loss, keep = tail_filtered_loss(losses, targets, l0, 0.25)
    assert keep.tolist() == [False, True, True]
    assert loss.item() == 3.0
    loss.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([[0., 0.], [1/3, 0.], [1/3, 1/3]]), atol=0, rtol=0)


def test_balanced_filter_drops_one_smallest_margin_per_length_group():
    lengths = torch.tensor([8, 1, 12, 16, 4, 10, 5, 14, 2, 7, 11, 3, 15, 6, 13, 9])
    supervised = torch.arange(16) < lengths[:, None]
    targets = torch.zeros_like(supervised, dtype=torch.long).masked_fill(~supervised, -1)
    losses = (17 - lengths).float()[:, None].expand_as(targets)
    margins = torch.tensor([1, 2, 0, 3, 6, 5, 4, 4, 9, 8, 11, 10, 13, 12, 15, 14])
    l0 = losses[:, 0] - margins[lengths - 1] + 16

    _, plain_keep = tail_filtered_loss(losses, targets, l0, 0.25)
    assert torch.equal(plain_keep, lengths > 4)

    loss, keep = tail_filtered_loss(losses, targets, l0, 0.25, balance_length=True)
    expected = ~torch.isin(lengths, torch.tensor([3, 7, 10, 14]))
    assert torch.equal(keep, expected)
    torch.testing.assert_close(loss, losses[supervised & expected[:, None]].mean())

    loss, keep = tail_filtered_loss(losses[:1], targets[:1], l0[:1], 0.99, balance_length=True)
    assert keep.tolist() == [True]
    torch.testing.assert_close(loss, losses[:1][supervised[:1]].mean())

    loss, keep = tail_filtered_loss(losses, targets, l0, 0.0, balance_length=True)
    assert keep.all()
    torch.testing.assert_close(loss, losses[supervised].mean())


def test_random_filter_uses_only_its_generator_and_reduces_kept_tokens():
    losses = torch.arange(48, dtype=torch.float32).reshape(16, 3)
    targets = torch.zeros_like(losses, dtype=torch.long)
    targets[::2, 1:] = -1
    l0 = torch.zeros(16)
    rng_state = torch.get_rng_state()
    generator = torch.Generator().manual_seed(42)
    masks = []
    for _ in range(4):
        loss, keep = tail_filtered_loss(losses, targets, l0, 0.25, generator=generator)
        assert keep.sum().item() == 12
        torch.testing.assert_close(loss, losses[(targets != -1) & keep[:, None]].mean())
        masks.append(keep)
    assert not torch.equal(masks[0], masks[1])
    for token_losses, baseline in ((losses, l0), (losses.flip(0), l0), (losses, losses[:, 0])):
        generator = torch.Generator().manual_seed(42)
        for expected in masks:
            _, keep = tail_filtered_loss(token_losses, targets, baseline, 0.25, generator=generator)
            assert torch.equal(keep, expected)
    assert torch.equal(torch.get_rng_state(), rng_state)


def test_fixed_filter_uses_only_scores_and_reduces_kept_tokens():
    losses = torch.arange(48, dtype=torch.float32).reshape(16, 3)
    targets = torch.zeros_like(losses, dtype=torch.long)
    targets[::2, 1:] = -1
    l0 = torch.zeros(16)
    scores = torch.tensor([9., 3., 8., 7., 2., 6., 5., 4., 1., 10., 11., 0., 3., 12., 13., 14.])
    expected = torch.ones(16, dtype=torch.bool)
    expected[[1, 4, 8, 11]] = False
    for token_losses, baseline in ((losses, l0), (losses, l0), (losses.flip(0), l0), (losses, losses[:, 0])):
        loss, keep = tail_filtered_loss(token_losses, targets, baseline, 0.25, scores=scores)
        assert torch.equal(keep, expected)
        torch.testing.assert_close(loss, token_losses[(targets != -1) & expected[:, None]].mean())


def test_per_example_loss_normalizes_length_and_masks_empty_rows():
    targets = torch.tensor([[0, -1, -1], [0, 0, 0], [-1, -1, -1]])
    losses = torch.tensor([[3.0, 50.0, 50.0], [1.0, 3.0, 5.0], [float("nan"), 10.0, 10.0]])
    torch.testing.assert_close(per_example_loss(losses, targets), torch.tensor([3., 3., 0.]))
    loss, _ = tail_filtered_loss(losses[2:], targets[2:], torch.zeros(1), 0.99)
    assert loss.item() == 0.0


def test_never_drops_all_and_stably_breaks_ties():
    losses = torch.ones(3)
    assert tail_keep_mask(losses, losses, 0.5).tolist() == [False, False, True]
    assert tail_keep_mask(losses, losses, 0.99).tolist() == [False, False, True]
    assert tail_keep_mask(losses[:1], losses[:1], 0.99).tolist() == [True]


@pytest.mark.parametrize(("n", "c", "k", "expected"), [(4, 1, 1, 0.25), (4, 2, 2, 5/6), (4, 1, 4, 1), (4, 0, 4, 0)])
def test_pass_at_k(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


def test_gpt_per_token_loss_backpropagates_through_checkpointed_blocks():
    model = GPT(GPTConfig(sequence_len=65, vocab_size=64, n_layer=2, n_head=1, n_kv_head=1, n_embd=32))
    model.init_weights()
    model.gradient_checkpointing = True
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(64, (16, 65), generator=generator)
    y = torch.randint(64, x.shape, generator=generator)
    y[:, :4] = -1
    with torch.no_grad():
        ref = model(x, y)
    token_losses = model(x, y, loss_reduction="none")
    assert token_losses.shape == y.shape
    loss, _ = tail_filtered_loss(token_losses, y, torch.zeros(x.size(0)), 0.0)
    torch.testing.assert_close(loss, ref)
    loss.backward()
    for param in (model.lm_head.weight, model.transformer.h[-1].mlp.c_proj.weight):
        assert torch.isfinite(param.grad).all()
        assert param.grad.count_nonzero().item() > 0


def test_filtered_gradient_with_unequal_rank_counts():
    from nanochat.tail_filter import normalize_token_gradients, tail_loss_sum

    # The first row on each rank drops out. The remaining rows have 3 and 1 targets.
    grads = []
    for size, factor in [(3, 1.), (1, 5.)]:
        w = torch.tensor(1., requires_grad=True)
        targets = torch.zeros(2, 3, dtype=torch.long)
        targets[1, size:] = -1
        losses = w * torch.tensor([[100.] * 3, [factor] * 3])
        total, count, keep = tail_loss_sum(losses, targets, torch.zeros(2), .5,
                                           scores=torch.tensor([-1., 1.]))
        assert keep.tolist() == [False, True]
        assert count.item() == size
        total.backward()
        assert normalize_token_gradients([w], 4, micro_batches=1, world_size=2)
        grads.append(w.grad)
    assert torch.stack(grads).mean().item() == pytest.approx((3 + 5) / 4)
