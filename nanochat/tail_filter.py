import math

import torch


def per_example_loss(token_losses, targets):
    supervised = targets != -1
    return token_losses.masked_fill(~supervised, 0).sum(dim=1) / supervised.sum(dim=1).clamp_min(1)


def _drop_count(n, fraction):
    return min(n - 1, math.floor(n * fraction + 0.5))


def tail_keep_mask(lt, l0, fraction):
    drop = _drop_count(lt.numel(), fraction)
    keep = lt.new_ones(lt.shape, dtype=torch.bool)
    if drop > 0:
        keep[(lt - l0).argsort(stable=True)[:drop]] = False
    return keep


def _length_balanced_keep_mask(lt, l0, targets, fraction):
    drop = _drop_count(lt.numel(), fraction)
    keep = lt.new_ones(lt.shape, dtype=torch.bool)
    if drop > 0:
        order = (targets != -1).sum(dim=1).argsort(stable=True)
        margins = lt - l0
        for rows in torch.tensor_split(order, drop):
            keep[rows[margins[rows].argsort(stable=True)[:1]]] = False
    return keep


def tail_loss_sum(token_losses, targets, l0, fraction, *, generator=None, scores=None, balance_length: bool = False):
    if scores is not None:
        keep = tail_keep_mask(scores, 0, fraction)
    elif generator is None:
        lt = per_example_loss(token_losses.detach(), targets) if fraction else l0
        if balance_length and fraction > 0:
            keep = _length_balanced_keep_mask(lt, l0, targets, fraction)
        else:
            keep = tail_keep_mask(lt, l0, fraction)
    else:
        n = targets.size(0)
        drop = _drop_count(n, fraction)
        keep = targets.new_ones((n,), dtype=torch.bool)
        if drop > 0:
            dropped = torch.randperm(n, generator=generator, device="cpu")[:drop]
            keep[dropped.to(keep.device)] = False
    supervised = (targets != -1) & keep[:, None]
    return token_losses.masked_fill(~supervised, 0).sum(), supervised.sum(), keep


def tail_filtered_loss(token_losses, targets, l0, fraction, **options):
    total, count, keep = tail_loss_sum(token_losses, targets, l0, fraction, **options)
    loss = total / count.clamp_min(1)
    return loss, keep


def normalize_token_gradients(parameters, token_count, micro_batches, world_size=1):
    """Convert the mean of microbatch sums to a mean over retained tokens.

    The distributed optimizer averages ranks. token_count is the global count.
    Return False on an empty step so AdamW skips momentum and weight decay too.
    """
    if token_count == 0:
        return False
    scale = (world_size * micro_batches) / token_count
    for param in parameters:
        if param.grad is not None:
            param.grad.mul_(scale)
    return True
