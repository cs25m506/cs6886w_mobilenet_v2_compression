"""In-memory size accounting: baseline FP32 vs. packed compressed model (incl. overheads)."""
import torch.nn as nn

MiB = 2 ** 20


def _nbytes(t):
    return 0 if t is None else t.numel() * t.element_size()


def fp32_footprint(model):
    """Baseline = every parameter + buffer of the *unfolded* FP32 model (BN running stats included)."""
    total = sum(_nbytes(t) for t in list(model.parameters()) + list(model.buffers()))
    weights = sum(_nbytes(m.weight) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
    return total, weights


def size_report(fp32_model, packed):
    base_total, base_w = fp32_footprint(fp32_model)
    payload = mask = scales = bias = actp = 0
    n_w = nnz = 0
    for e in packed["layers"].values():
        payload += _nbytes(e["w_data"]); mask += _nbytes(e["mask"]); scales += _nbytes(e["w_scale"])
        bias += _nbytes(e["bias"]); actp += _nbytes(e["a_qparams"])
        n = 1
        for d in e["shape"]:
            n *= d
        n_w += n; nnz += e["nnz"]
    comp_total = payload + mask + scales + bias + actp
    comp_w = payload + mask + scales
    return dict(
        baseline_total_bytes=base_total, baseline_weight_bytes=base_w,
        weight_payload_bytes=payload, sparsity_mask_bytes=mask, weight_scale_bytes=scales,
        bias_bytes=bias, act_qparam_bytes=actp, overhead_bytes=mask + scales + bias + actp,
        compressed_total_bytes=comp_total,
        baseline_model_mb=base_total / MiB, compressed_model_mb=comp_total / MiB,
        model_compression_ratio=base_total / comp_total,
        weight_compression_ratio=base_w / comp_w,                 # incl. scales + mask
        weight_compression_ratio_no_overhead=base_w / payload,
        weight_sparsity=1 - nnz / n_w,
    )
