"""Drop-in quantised replacements for nn.Conv2d / nn.Linear.

Each layer = input ActQuantizer  ->  op with fake-quantised (and optionally masked) weight.
Bias stays FP32 (it is tiny: 1 value / output channel and is counted as overhead).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantizers import ActQuantizer, WeightQuantizer


class _QuantBase(nn.Module):
    def _init_common(self, layer, w_bits, a_bits, per_channel, act_mode, act_percentile):
        self.weight = nn.Parameter(layer.weight.detach().clone())
        self.bias = nn.Parameter(layer.bias.detach().clone()) if layer.bias is not None else None
        self.register_buffer("mask", torch.ones_like(self.weight))   # pruning mask (1 = keep)
        self.w_quant = WeightQuantizer(w_bits, per_channel)
        self.a_quant = ActQuantizer(a_bits, act_mode, act_percentile)

    @property
    def w_bits(self):
        return self.w_quant.bits

    @property
    def a_bits(self):
        return self.a_quant.bits

    def quantized_weight(self):
        return self.w_quant(self.weight * self.mask)


class QuantConv2d(_QuantBase):
    def __init__(self, conv: nn.Conv2d, w_bits=8, a_bits=8, per_channel=True, act_mode="percentile",
                 act_percentile=99.99):
        super().__init__()
        self.in_channels, self.out_channels = conv.in_channels, conv.out_channels
        self.kernel_size, self.stride, self.padding = conv.kernel_size, conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self._init_common(conv, w_bits, a_bits, per_channel, act_mode, act_percentile)

    @property
    def is_depthwise(self):
        return self.groups > 1 and self.groups == self.in_channels

    def forward(self, x):
        x = self.a_quant(x)
        return F.conv2d(x, self.quantized_weight(), self.bias, self.stride, self.padding,
                        self.dilation, self.groups)

    def extra_repr(self):
        return (f"{self.in_channels}, {self.out_channels}, k={self.kernel_size}, s={self.stride}, "
                f"g={self.groups}")


class QuantLinear(_QuantBase):
    def __init__(self, fc: nn.Linear, w_bits=8, a_bits=8, per_channel=True, act_mode="percentile",
                 act_percentile=99.99):
        super().__init__()
        self.in_features, self.out_features = fc.in_features, fc.out_features
        self._init_common(fc, w_bits, a_bits, per_channel, act_mode, act_percentile)

    is_depthwise = False

    def forward(self, x):
        return F.linear(self.a_quant(x), self.quantized_weight(), self.bias)


def quant_layers(model):
    """Ordered list of (name, module) for every quantised layer."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (QuantConv2d, QuantLinear))]
