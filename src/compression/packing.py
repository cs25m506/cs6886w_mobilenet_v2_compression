"""Real sub-byte storage: pack quantised integers into uint8 buffers and run inference from them.

Why: PyTorch has no 2/3/4/6-bit dtypes, so a fake-quantised model still occupies 32 bit/weight
in RAM. Here the integer codes are bit-packed into ``torch.uint8`` tensors; the resulting
``PackedConv2d`` / ``PackedLinear`` modules keep ONLY these packed buffers (+ scales/bias) resident
and de-quantise one layer at a time inside ``forward``. Hence the model's resident in-memory size
is exactly ``sum(buffer.nbytes)`` (see ``resident_bytes``).

Per-layer storage formats
  fp32   : weight kept as float32 (only if bits >= 32)
  dense  : ceil(N*b/8) bytes  of offset-binary codes u = q + (2^(b-1)-1)
  sparse : ceil(N/8) bytes bitmap  +  ceil(nnz*b/8) bytes codes of the kept weights
The cheaper of dense/sparse is selected automatically.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bn_fold import fold_bn
from .quant_layers import QuantConv2d, quant_layers
from .quantizers import quantize_weight


# ----------------------------------------------------------------------------- bit packing
def pack_bits(u: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack non-negative ints (< 2^bits) LSB-first into a flat uint8 tensor."""
    u = u.flatten().to(torch.int64).cpu()
    shifts = torch.arange(bits, dtype=torch.int64)
    bitstream = ((u.unsqueeze(1) >> shifts) & 1).to(torch.uint8).flatten()
    pad = (-bitstream.numel()) % 8
    if pad:
        bitstream = torch.cat([bitstream, torch.zeros(pad, dtype=torch.uint8)])
    byte_bits = bitstream.view(-1, 8).to(torch.int64) << torch.arange(8, dtype=torch.int64)
    return byte_bits.sum(1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    dev = packed.device
    bitstream = ((packed.to(torch.int64).unsqueeze(1) >> torch.arange(8, device=dev)) & 1).flatten()
    bitstream = bitstream[: numel * bits].view(numel, bits)
    return (bitstream << torch.arange(bits, device=dev)).sum(1)


# ----------------------------------------------------------------------------- export
@torch.no_grad()
def _export_layer(m):
    w = (m.weight * m.mask).detach().cpu().float()
    e = dict(kind="conv" if isinstance(m, QuantConv2d) else "linear", shape=list(w.shape),
             w_bits=m.w_bits, a_bits=m.a_bits,
             bias=None if m.bias is None else m.bias.detach().cpu().float().clone())
    if e["kind"] == "conv":
        e.update(stride=m.stride, padding=m.padding, dilation=m.dilation, groups=m.groups)
    # activation params: (scale, zero_point) as 2 x fp32
    if m.a_bits < 32:
        s, z = m.a_quant.qparams()
        e["a_qparams"] = torch.stack([s.float(), z.float()]).cpu()
    else:
        e["a_qparams"] = None
    if m.w_bits >= 32:
        e.update(format="fp32", w_data=w.clone(), w_scale=None, mask=None, nnz=w.numel())
        return e
    clip = None if m.w_quant.clip is None else m.w_quant.clip.detach().cpu()
    q, s = quantize_weight(w, m.w_bits, m.w_quant.per_channel, clip)
    qmax = 2 ** (m.w_bits - 1) - 1
    u = (q + qmax).to(torch.int64).flatten()
    keep = m.mask.detach().cpu().flatten().bool()
    n, nnz, b = u.numel(), int(keep.sum()), m.w_bits
    dense_bytes = (n * b + 7) // 8
    sparse_bytes = (n + 7) // 8 + (nnz * b + 7) // 8
    e["w_scale"] = s.flatten().float().clone()
    e["nnz"] = nnz
    if nnz < n and sparse_bytes < dense_bytes:
        e.update(format="sparse", w_data=pack_bits(u[keep], b), mask=pack_bits(keep.to(torch.int64), 1))
    else:
        e.update(format="dense", w_data=pack_bits(u, b), mask=None)
    return e


def export_packed(qmodel):
    return {"layers": {name: _export_layer(m) for name, m in quant_layers(qmodel)}}


def _entry_tensors(e):
    return [t for t in (e["w_data"], e["mask"], e["w_scale"], e["bias"], e["a_qparams"]) if t is not None]


def packed_nbytes(packed):
    """Bytes of every tensor that must live in memory (python ints for shapes are ignored)."""
    return sum(t.numel() * t.element_size() for e in packed["layers"].values() for t in _entry_tensors(e))


# ----------------------------------------------------------------------------- packed inference
class _PackedBase(nn.Module):
    def __init__(self, e):
        super().__init__()
        self.fmt, self.shape, self.w_bits, self.a_bits = e["format"], e["shape"], e["w_bits"], e["a_bits"]
        self.register_buffer("w_data", e["w_data"].clone())
        for k in ("mask", "w_scale", "bias", "a_qparams"):
            self.register_buffer(k, None if e[k] is None else e[k].clone())

    def dequant_weight(self):
        if self.fmt == "fp32":
            return self.w_data
        n = 1
        for d in self.shape:
            n *= d
        qmax = 2 ** (self.w_bits - 1) - 1
        if self.fmt == "dense":
            u = unpack_bits(self.w_data, self.w_bits, n)
        else:
            keep = unpack_bits(self.mask, 1, n).bool()
            u = torch.full((n,), qmax, dtype=torch.int64, device=self.w_data.device)   # code of 0
            u[keep] = unpack_bits(self.w_data, self.w_bits, int(keep.sum()))
        q = (u - qmax).float().view(self.shape)
        s = self.w_scale.view(-1, *([1] * (len(self.shape) - 1))) if self.w_scale.numel() > 1 else self.w_scale
        return q * s

    def quant_act(self, x):
        if self.a_qparams is None:
            return x
        s, z = self.a_qparams[0], self.a_qparams[1]
        q = torch.clamp(torch.round(x / s) + z, 0, 2 ** self.a_bits - 1)
        return (q - z) * s


class PackedConv2d(_PackedBase):
    def __init__(self, e):
        super().__init__(e)
        self.stride, self.padding, self.dilation, self.groups = e["stride"], e["padding"], e["dilation"], e["groups"]

    def forward(self, x):
        return F.conv2d(self.quant_act(x), self.dequant_weight(), self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


class PackedLinear(_PackedBase):
    def forward(self, x):
        return F.linear(self.quant_act(x), self.dequant_weight(), self.bias)


def _set_module(root, dotted, new):
    parent = root
    *path, last = dotted.split(".")
    for p in path:
        parent = getattr(parent, p)
    setattr(parent, last, new)


def build_packed_model(packed, model_fn):
    """``model_fn()`` must return the (untrained) FP32 architecture; BN is folded to Identity and
    every Conv/Linear is swapped for its packed counterpart, so nothing else stays resident."""
    model = fold_bn(model_fn().eval())
    for name, e in packed["layers"].items():
        _set_module(model, name, PackedConv2d(e) if e["kind"] == "conv" else PackedLinear(e))
    leftover = sum(p.numel() for p in model.parameters())
    assert leftover == 0, f"{leftover} FP32 parameters still resident"
    return model.eval()


def resident_bytes(model):
    """Actual bytes held by a module's parameters + buffers (what lives in RAM/VRAM)."""
    return sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
