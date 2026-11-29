"""Activation compression measurement.

Definition (stated in the report): the *activations* are the input feature maps of every
Conv2d / Linear layer for ONE 3x32x32 image (batch = 1) -- exactly the tensors our ActQuantizers
quantise. FP32 cost = numel * 32 bit; compressed cost = numel * a_bits + 64 bit (fp32 scale +
zero-point) per quantiser. We report both
  * total activation volume (sum over all layers)  and
  * peak = largest single activation tensor (dominates working memory with layer-by-layer execution).
"""
import torch

from .quant_layers import quant_layers


@torch.no_grad()
def profile_activations(qmodel, device="cpu", input_shape=(1, 3, 32, 32)):
    records, hooks = [], []
    for name, m in quant_layers(qmodel):
        def hook(mod, inp, name=name):
            records.append((name, inp[0][0].numel(), mod.a_bits))   # per-sample numel
        hooks.append(m.register_forward_pre_hook(hook))
    qmodel.eval()
    qmodel(torch.zeros(input_shape, device=device))
    for h in hooks:
        h.remove()
    fp32_bits = sum(n * 32 for _, n, _ in records)
    q_bits = sum(n * min(b, 32) + (64 if b < 32 else 0) for _, n, b in records)
    peak_fp32 = max(n * 32 for _, n, _ in records)
    peak_q = max(n * min(b, 32) for _, n, b in records)
    return dict(
        act_tensors=len(records),
        act_elements=sum(n for _, n, _ in records),
        act_fp32_kb=fp32_bits / 8 / 1024, act_quant_kb=q_bits / 8 / 1024,
        act_compression_ratio=fp32_bits / q_bits,
        act_peak_fp32_kb=peak_fp32 / 8 / 1024, act_peak_quant_kb=peak_q / 8 / 1024,
        act_peak_compression_ratio=peak_fp32 / peak_q,
    )
