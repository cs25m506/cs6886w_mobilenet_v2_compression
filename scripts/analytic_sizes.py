"""Torch-free analytic size calculator for the CIFAR MobileNet-v2 (mirrors src/model.py and the
accounting in src/compression). Used to cross-check the numbers printed by test.py.

    python scripts/analytic_sizes.py --w 4 --a 8 --prune 0.5
"""
import argparse

SETTING = [[1, 16, 1, 1], [6, 24, 2, 1], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]


def layers():
    """(kind, cin, cout, k, groups, in_hw) for every conv/linear + BN channel list."""
    L, bn, hw, c = [], [], 32, 32
    L.append(("conv", 3, 32, 3, 1, 32)); bn.append(32)
    for t, co, n, s in SETTING:
        for i in range(n):
            st = s if i == 0 else 1
            h = c * t
            if t != 1:
                L.append(("conv", c, h, 1, 1, hw)); bn.append(h)
            L.append(("dw", h, h, 3, h, hw)); bn.append(h)
            hw = hw // st
            L.append(("conv", h, co, 1, 1, hw)); bn.append(co)
            c = co
    L.append(("conv", c, 1280, 1, 1, hw)); bn.append(1280)
    L.append(("fc", 1280, 10, 1, 1, 1))
    return L, bn


def report(w, a, prune, fl=8, prune_dw=False, dw_bits=0):
    L, bn = layers()
    nw = [co * (ci // g) * k * k for _, ci, co, k, g, _ in L]
    base_w = sum(nw) * 4
    base_total = base_w + 10 * 4 + sum(bn) * 4 * 4 + len(bn) * 8   # fc bias, BN g/b/mu/var, counter
    elig = [i for i, l in enumerate(L) if 0 < i < len(L) - 1 and (l[0] != "dw" or prune_dw)]
    tot_e = sum(nw[i] for i in elig)
    payload = mask = scales = bias = actp = 0
    act_fp = act_q = 0
    for i, (kind, ci, co, k, g, hw) in enumerate(L):
        wb = max(w, fl) if i in (0, len(L) - 1) else w
        ab = max(a, fl) if i in (0, len(L) - 1) else a
        if dw_bits and kind == "dw":
            wb = max(wb, dw_bits)
        n = nw[i]
        nnz = n - round(prune * n) if (i in elig and prune > 0) else n
        dense = (n * wb + 7) // 8
        sparse = (n + 7) // 8 + (nnz * wb + 7) // 8
        if nnz < n and sparse < dense:
            mask += (n + 7) // 8; payload += (nnz * wb + 7) // 8
        else:
            payload += dense
        scales += co * 4 if wb < 32 else 0; bias += co * 4; actp += 8 if ab < 32 else 0
        an = ci * hw * hw
        act_fp += an * 32; act_q += an * min(ab, 32) + (64 if ab < 32 else 0)
    comp = payload + mask + scales + bias + actp
    return dict(params=sum(nw) + sum(bn) * 2 + 10, base_mib=base_total / 2**20, comp_mib=comp / 2**20,
                model_cr=base_total / comp, weight_cr=base_w / (payload + mask + scales),
                act_cr=act_fp / act_q, act_fp32_kb=act_fp / 8 / 1024, act_q_kb=act_q / 8 / 1024,
                overhead_kb=(mask + scales + bias + actp) / 1024, eligible_frac=tot_e / sum(nw))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--w", type=int, default=8); p.add_argument("--a", type=int, default=8)
    p.add_argument("--prune", type=float, default=0.0); p.add_argument("--dw_bits", type=int, default=0)
    r = p.parse_args()
    for k, v in report(r.w, r.a, r.prune, dw_bits=r.dw_bits).items():
        print(f"{k:15s} {v:.4f}" if isinstance(v, float) else f"{k:15s} {v}")
