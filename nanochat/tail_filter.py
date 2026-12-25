import math

import torch


def per_example_loss(token_losses, targets):
    supervised = targets != -1
    return token_losses.masked_fill(~supervised, 0).sum(dim=1) / supervised.sum(dim=1).clamp_min(1)


def tail_keep_mask(lt, l0, fraction):
    drop = min(lt.numel() - 1, math.floor(lt.numel() * fraction + 0.5))
    keep = lt.new_ones(lt.shape, dtype=torch.bool)
    if drop > 0:
        keep[(lt - l0).argsort(stable=True)[:drop]] = False
    return keep


def tail_filtered_loss(token_losses, targets, l0, fraction):
    lt = per_example_loss(token_losses.detach(), targets) if fraction else l0
    keep = tail_keep_mask(lt, l0, fraction)
    supervised = (targets != -1) & keep[:, None]
    loss = token_losses.masked_fill(~supervised, 0).sum() / supervised.sum().clamp_min(1)
    return loss, keep
