"""Uniform (linear) quantisers written from scratch.

Weights     : symmetric, signed, per-output-channel (or per-tensor) scale,
              q = clamp(round(w / s), -(2^(b-1)-1), 2^(b-1)-1),  s = max|w_c| / (2^(b-1)-1)
              -> zero is exactly representable (needed for pruned weights), no zero-point to store.
Activations : asymmetric, unsigned, per-tensor (scale, zero_point) calibrated offline,
              q = clamp(round(x / s) + z, 0, 2^b - 1).  Asymmetric because most MobileNet-v2
              layer inputs are post-ReLU6 (>= 0) while projection outputs / the input image are signed.
Gradients use the Straight-Through Estimator (STE) so the same modules serve QAT.
"""
import torch
import torch.nn as nn


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def quantize_weight(w, bits, per_channel=True, clip=None):
    """Return integer tensor q (float dtype) and scale s such that w ~= q * s.
    ``clip`` (per-channel ratio in (0,1], optional) shrinks the range: s = clip*max|w| / qmax."""
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        dims = tuple(range(1, w.dim()))
        max_abs = w.detach().abs().amax(dim=dims, keepdim=True)
    else:
        max_abs = w.detach().abs().max().reshape([1] * w.dim())
    if clip is not None:
        max_abs = max_abs * clip.view_as(max_abs) if clip.numel() == max_abs.numel() else max_abs * clip
    scale = (max_abs / qmax).clamp(min=1e-8)
    q = torch.clamp(RoundSTE.apply(w / scale), -qmax, qmax)
    return q, scale


@torch.no_grad()
def mse_optimal_clip(w, bits, per_channel=True, grid=torch.linspace(0.5, 1.0, 26)):
    """Per-channel grid search for the clipping ratio that minimises ||w - Q(w)||^2.
    Trades a little clipping error on outliers for a finer grid -- large gain at <=4 bit."""
    n_out = w.shape[0] if per_channel else 1
    best_err = torch.full((n_out,), float("inf"), device=w.device)
    best = torch.ones(n_out, device=w.device)
    dims = tuple(range(1, w.dim())) if per_channel else tuple(range(w.dim()))
    for r in grid.to(w.device):
        c = torch.full((n_out,), float(r), device=w.device)
        q, s = quantize_weight(w, bits, per_channel, c)
        err = (q * s - w).pow(2).sum(dim=dims).reshape(n_out)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best = torch.where(better, c, best)
    return best


class WeightQuantizer(nn.Module):
    def __init__(self, bits=8, per_channel=True):
        super().__init__()
        if bits < 32 and bits < 2:
            raise ValueError("weight bits must be >= 2 (symmetric signed grid)")
        self.bits, self.per_channel = bits, per_channel
        self.register_buffer("clip", None)          # set by apply.optimize_weight_clipping

    def forward(self, w):
        if self.bits >= 32:
            return w
        q, s = quantize_weight(w, self.bits, self.per_channel, self.clip)
        return q * s

    def extra_repr(self):
        return f"bits={self.bits}, per_channel={self.per_channel}"


class ActQuantizer(nn.Module):
    """Per-tensor asymmetric fake-quantiser with offline range calibration."""

    def __init__(self, bits=8, mode="percentile", percentile=99.99, momentum=0.1, max_samples=200_000):
        super().__init__()
        self.bits, self.mode, self.percentile = bits, mode, percentile
        self.momentum, self.max_samples = momentum, max_samples
        self.calibrating = False
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(0.0))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def observe(self, x):
        x = x.detach().float().flatten()
        if self.mode == "percentile":
            if x.numel() > self.max_samples:   # torch.quantile has an input-size limit
                x = x[torch.randint(0, x.numel(), (self.max_samples,), device=x.device)]
            p = self.percentile / 100.0
            lo, hi = torch.quantile(x, 1 - p), torch.quantile(x, p)
        else:
            lo, hi = x.min(), x.max()
        if not bool(self.initialized):
            self.min_val.copy_(lo); self.max_val.copy_(hi); self.initialized.fill_(True)
        else:                                  # EMA over calibration batches
            self.min_val.mul_(1 - self.momentum).add_(self.momentum * lo)
            self.max_val.mul_(1 - self.momentum).add_(self.momentum * hi)

    def qparams(self):
        """(scale, zero_point) -- range is widened to include 0 so zero is exact."""
        qmax = 2 ** self.bits - 1
        lo = torch.clamp(self.min_val, max=0.0)
        hi = torch.clamp(self.max_val, min=0.0)
        scale = ((hi - lo) / qmax).clamp(min=1e-8)
        zp = torch.clamp(torch.round(-lo / scale), 0, qmax)
        return scale, zp

    def forward(self, x):
        if self.bits >= 32:
            return x
        if self.calibrating:
            self.observe(x)
            return x
        if not bool(self.initialized):
            return x                                # not calibrated yet -> pass-through
        qmax = 2 ** self.bits - 1
        scale, zp = self.qparams()
        q = torch.clamp(RoundSTE.apply(x / scale) + zp, 0, qmax)
        return (q - zp) * scale

    def extra_repr(self):
        return f"bits={self.bits}, mode={self.mode}"
