"""Global unstructured magnitude pruning implemented with explicit masks."""
import torch

from .quant_layers import quant_layers


@torch.no_grad()
def global_magnitude_prune(model, amount, prune_depthwise=False, skip_first_last=True):
    """Zero the ``amount`` fraction of smallest-|w| weights over all eligible layers.

    Depthwise 3x3 kernels (only 9 weights / channel) and the first/last layers are skipped by
    default because they are tiny and very sensitive.
    Returns the achieved sparsity over eligible layers.
    """
    if amount <= 0:
        return 0.0
    layers = quant_layers(model)
    elig = []
    for i, (_, m) in enumerate(layers):
        if skip_first_last and i in (0, len(layers) - 1):
            continue
        if m.is_depthwise and not prune_depthwise:
            continue
        elig.append(m)
    scores = torch.cat([m.weight.detach().abs().flatten() for m in elig])
    k = int(amount * scores.numel())
    if k < 1:
        return 0.0
    thr = torch.kthvalue(scores.cpu(), k).values.item()
    pruned = total = 0
    for m in elig:
        m.mask.copy_((m.weight.abs() > thr).float())
        pruned += (m.mask == 0).sum().item()
        total += m.mask.numel()
    return pruned / total
