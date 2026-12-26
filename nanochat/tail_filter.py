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


def tail_filtered_loss(token_losses, targets, l0, fraction, *, generator=None, scores=None):
    if scores is not None:
        keep = tail_keep_mask(scores, 0, fraction)
    elif generator is None:
        lt = per_example_loss(token_losses.detach(), targets) if fraction else l0
        keep = tail_keep_mask(lt, l0, fraction)
    else:
        n = targets.size(0)
        drop = _drop_count(n, fraction)
        keep = targets.new_ones((n,), dtype=torch.bool)
        if drop > 0:
            dropped = torch.randperm(n, generator=generator, device="cpu")[:drop]
            keep[dropped.to(keep.device)] = False
    supervised = (targets != -1) & keep[:, None]
    loss = token_losses.masked_fill(~supervised, 0).sum() / supervised.sum().clamp_min(1)
    return loss, keep
