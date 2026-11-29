"""Turn a trained FP32 MobileNet-v2 into a quantised model + calibration / QAT helpers."""
import copy

import torch
import torch.nn as nn

from .bn_fold import fold_bn
from .quant_layers import QuantConv2d, QuantLinear, quant_layers
from .quantizers import ActQuantizer, mse_optimal_clip


def _replaceable(model):
    out = []
    for _, parent in model.named_modules():
        for cname, child in parent.named_children():
            if isinstance(child, (nn.Conv2d, nn.Linear)):
                out.append((parent, cname, child))
    return out


def quantize_model(fp32_model, w_bits=8, a_bits=8, per_channel=True, act_mode="percentile",
                   act_percentile=99.99, first_last_bits=8, fold=True, dw_bits=0):
    """Return a NEW model (input untouched) where every Conv2d/Linear is quantised.

    Exception policy: the first conv (sees raw image) and the classifier get
    max(bits, first_last_bits) -- they hold <1% of weights but dominate the accuracy loss.
    ``dw_bits`` > 0 gives depthwise 3x3 weights max(w_bits, dw_bits): they are only 2.9 % of the
    weights (64,224) but have 9 weights/channel, so they are the most quantisation-sensitive.
    """
    model = copy.deepcopy(fp32_model).cpu().eval()
    if fold:
        fold_bn(model)
    layers = _replaceable(model)
    for i, (parent, name, m) in enumerate(layers):
        wb, ab = w_bits, a_bits
        if first_last_bits and i in (0, len(layers) - 1):
            wb, ab = max(w_bits, first_last_bits), max(a_bits, first_last_bits)
        if dw_bits and isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels:
            wb = max(wb, dw_bits)
        cls = QuantConv2d if isinstance(m, nn.Conv2d) else QuantLinear
        setattr(parent, name, cls(m, wb, ab, per_channel, act_mode, act_percentile))
    return model


@torch.no_grad()
def calibrate(model, loader, device, num_batches=32):
    """Observe activation ranges on un-augmented training images."""
    aqs = [m for m in model.modules() if isinstance(m, ActQuantizer)]
    for a in aqs:
        a.calibrating = True
        a.initialized.fill_(False)
    model.eval()
    for i, (x, _) in enumerate(loader):
        if i >= num_batches:
            break
        model(x.to(device))
    for a in aqs:
        a.calibrating = False


def layer_table(model):
    rows = []
    for name, m in quant_layers(model):
        rows.append(dict(layer=name, type=type(m).__name__, shape=list(m.weight.shape),
                         depthwise=bool(m.is_depthwise), w_bits=m.w_bits, a_bits=m.a_bits,
                         sparsity=round(1 - m.mask.mean().item(), 4)))
    return rows


@torch.no_grad()
def optimize_weight_clipping(model):
    """Set an MSE-optimal per-channel clip ratio on every quantised layer (after pruning)."""
    for _, m in quant_layers(model):
        if m.w_bits < 32:
            m.w_quant.clip = mse_optimal_clip(m.weight * m.mask, m.w_bits, m.w_quant.per_channel)
