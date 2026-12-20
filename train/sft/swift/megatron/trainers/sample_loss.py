# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.distributed as dist


def sample_loss_stats(losses, labels, group_ids, num_groups, loss_scale=None, cp_group=None, cp_size=1, cp_rank=0):
    """Sum sample means with CP-global denominators and a single sample-count owner.

    MCore's per-token normalization reduces the returned count over DP*CP. Returning
    a count on CP rank zero only makes that machinery normalize by original samples.
    Each rank keeps just its local numerator so backward never duplicates CP gradients.
    """
    if losses.shape != labels.shape or losses.shape != group_ids.shape:
        raise ValueError('Losses, labels and sample IDs must have the same shape.')
    ids = group_ids.reshape(-1).long()
    valid = (labels != -100).reshape(-1)
    weights = valid.float()
    if loss_scale is not None:
        weights = weights * loss_scale.reshape(-1)
    sums = losses.new_zeros(num_groups, dtype=torch.float32)
    sums.scatter_add_(0, ids, losses.float().reshape(-1) * weights)
    counts = losses.new_zeros(num_groups, dtype=torch.float32)
    counts.scatter_add_(0, ids, valid.float())
    if cp_size > 1:
        dist.all_reduce(counts, group=cp_group)
    loss = (sums / counts.clamp_min(1)).sum()
    count = (counts > 0).sum().to(torch.int)
    if cp_rank != 0:
        count = count * 0
    return loss, count, torch.stack((loss.detach(), count.float()))
