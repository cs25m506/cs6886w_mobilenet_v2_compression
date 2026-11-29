"""Fold BatchNorm2d into the preceding Conv2d (inference-time re-parameterisation).

  y = gamma * (W*x + b - mu) / sqrt(var + eps) + beta
    = (W * g) * x + (beta + (b - mu) * g),     g = gamma / sqrt(var + eps)

After folding, every BN is replaced by nn.Identity and the conv receives a bias.
This removes 4 BN tensors/channel (+ int64 counter) and leaves 1 bias/channel.
"""
import torch
import torch.nn as nn


@torch.no_grad()
def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    g = (bn.weight if bn.affine else torch.ones_like(bn.running_var)) / torch.sqrt(bn.running_var + bn.eps)
    beta = bn.bias if bn.affine else torch.zeros_like(bn.running_mean)
    conv.weight.mul_(g.view(-1, 1, 1, 1))
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    conv.bias = nn.Parameter(beta + (b - bn.running_mean) * g)


def fold_bn(model: nn.Module) -> nn.Module:
    """In-place: fold every (Conv2d, BatchNorm2d) adjacent pair inside any nn.Sequential."""
    for child in model.children():
        if isinstance(child, nn.Sequential):
            for i in range(len(child) - 1):
                if isinstance(child[i], nn.Conv2d) and isinstance(child[i + 1], nn.BatchNorm2d):
                    fold_conv_bn(child[i], child[i + 1])
                    child[i + 1] = nn.Identity()
        fold_bn(child)
    return model
