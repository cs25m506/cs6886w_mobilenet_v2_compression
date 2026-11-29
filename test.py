"""Q2-Q4 -- compress the trained MobileNet-v2 and report accuracy + in-memory compression.

Template-compatible interface:
    python test.py --weight_quant_bits 8 --activation_quant_bits 8
Extended:
    python test.py --weight_quant_bits 4 --activation_quant_bits 6 --prune_amount 0.5 --qat_epochs 10 --wandb

Steps: load FP32 -> fold BN -> quantise (first/last kept >=8 bit) -> optional magnitude pruning ->
calibrate activation ranges on train images -> optional QAT -> eval (fake-quant) -> bit-pack ->
rebuild packed model -> eval again from packed buffers -> size / activation accounting -> log.
"""
import argparse
import csv
import os

import torch
import torch.nn as nn

from configs import CFG
from src.compression import (calibrate, export_packed, global_magnitude_prune, profile_activations,
                             quantize_model, size_report)
from src.compression.apply import layer_table, optimize_weight_clipping
from src.compression.packing import build_packed_model, packed_nbytes, resident_bytes
from src.dataset import get_calib_loader, get_loaders
from src.engine import evaluate, train_one_epoch
from src.model import build_model
from src.optimizer_factory import build_optimizer, build_warmup_cosine
from src.utils import get_device, load_checkpoint, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Compress MobileNet-v2 / CIFAR-10")
    a = p.add_argument
    a("--ckpt", default="./checkpoints/mobilenetv2_cifar10_fp32.pth")
    a("--data_dir", default=CFG["data_dir"]); a("--num_workers", type=int, default=CFG["num_workers"])
    a("--width_mult", type=float, default=CFG["width_mult"])
    a("--weight_quant_bits", type=int, default=CFG["weight_quant_bits"])
    a("--activation_quant_bits", type=int, default=CFG["activation_quant_bits"])
    a("--per_tensor", action="store_true", help="per-tensor instead of per-channel weight scales")
    a("--act_calib", choices=["minmax", "percentile"], default=CFG["act_calib"])
    a("--act_percentile", type=float, default=CFG["act_percentile"])
    a("--calib_batches", type=int, default=CFG["calib_batches"])
    a("--first_last_bits", type=int, default=CFG["first_last_bits"])
    a("--dw_bits", type=int, default=0, help="min bits for depthwise weights (0 = same as others)")
    a("--no_mse_clip", action="store_true", help="disable MSE-optimal per-channel weight clipping")
    a("--kd_alpha", type=float, default=0.7, help="weight of distillation loss during QAT (0 = plain CE)")
    a("--kd_T", type=float, default=4.0, help="distillation temperature")
    a("--prune_amount", type=float, default=CFG["prune_amount"])
    a("--prune_depthwise", action="store_true")
    a("--qat_epochs", type=int, default=CFG["qat_epochs"]); a("--qat_lr", type=float, default=CFG["qat_lr"])
    a("--batch_size", type=int, default=CFG["batch_size"])
    a("--seed", type=int, default=CFG["seed"])
    a("--results_csv", default=os.path.join(CFG["results_dir"], "compression_results.csv"))
    a("--save_packed", action="store_true", help="save packed model to checkpoints/")
    a("--wandb", action="store_true"); a("--wandb_project", default=CFG["wandb_project"])
    return p.parse_args()


class KDLoss(nn.Module):
    """alpha * T^2 * KL(student_T || teacher_T) + (1-alpha) * CE.  The FP32 model is the teacher, so
    the quantised student matches its soft logits -- recovers more accuracy than CE alone at <=4 bit."""

    def __init__(self, teacher, alpha=0.7, T=4.0):
        super().__init__()
        object.__setattr__(self, "teacher", teacher.eval())   # NOT a submodule: .train() must not reach it
        self.alpha, self.T = alpha, T
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.1)
        self._x = None

    def set_input(self, x):
        self._x = x

    def forward(self, out, y):
        with torch.no_grad():
            t = self.teacher(self._x)
        kl = nn.functional.kl_div(nn.functional.log_softmax(out / self.T, 1),
                                  nn.functional.softmax(t / self.T, 1), reduction="batchmean")
        return self.alpha * self.T ** 2 * kl + (1 - self.alpha) * self.ce(out, y)


class _KDModel(nn.Module):
    """Wrapper that hands the current input batch to KDLoss (keeps engine.train_one_epoch unchanged)."""

    def __init__(self, student, kd):
        super().__init__()
        self.student, self.kd = student, kd

    def forward(self, x):
        self.kd.set_input(x)
        return self.student(x)


def qat(model, train_loader, test_loader, device, epochs, lr, teacher=None, kd_alpha=0.7, kd_T=4.0):
    """Quantisation-aware fine-tuning with STE; activation ranges stay frozen, masks stay fixed."""
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    if teacher is not None and kd_alpha > 0:
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        crit = KDLoss(teacher.to(device), kd_alpha, kd_T)
        train_model = _KDModel(model, crit)
    else:
        train_model = model
    opt = build_optimizer("sgd", model, lr, weight_decay=0.0)
    sch = build_warmup_cosine(opt, epochs * len(train_loader), 0)
    for ep in range(1, epochs + 1):
        tl, ta = train_one_epoch(train_model, train_loader, crit, opt, device, None, sch)
        _, va = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
        print(f"  QAT [{ep}/{epochs}] train {tl:.3f}/{ta:.2f}%  test {va:.2f}%")


def main():
    args = parse_args()
    run = None
    if args.wandb:                      # init first so a W&B sweep can override the CLI args
        import wandb
        run = wandb.init(project=args.wandb_project, config=vars(args))
        for k, v in dict(wandb.config).items():
            if hasattr(args, k):
                setattr(args, k, v)
    set_seed(args.seed)
    device = get_device()
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers, seed=args.seed)
    calib_loader = get_calib_loader(args.data_dir, args.batch_size, args.calib_batches, seed=args.seed)
    crit = nn.CrossEntropyLoss()

    model_fn = lambda: build_model(10, args.width_mult)     # noqa: E731
    fp32 = model_fn()
    load_checkpoint(args.ckpt, fp32, "cpu")
    _, fp32_acc = evaluate(fp32.to(device), test_loader, crit, device)
    fp32 = fp32.cpu()

    wb, ab = args.weight_quant_bits, args.activation_quant_bits
    q = quantize_model(fp32, wb, ab, not args.per_tensor, args.act_calib, args.act_percentile,
                       args.first_last_bits, dw_bits=args.dw_bits)
    sparsity = global_magnitude_prune(q, args.prune_amount, args.prune_depthwise)
    if not args.no_mse_clip:
        optimize_weight_clipping(q)
    q = q.to(device)
    calibrate(q, calib_loader, device, args.calib_batches)
    _, ptq_acc = evaluate(q, test_loader, crit, device)
    print(f"FP32 {fp32_acc:.2f}% | PTQ w{wb}/a{ab} prune={args.prune_amount} -> {ptq_acc:.2f}%")
    q_acc = ptq_acc
    if args.qat_epochs > 0:
        qat(q, train_loader, test_loader, device, args.qat_epochs, args.qat_lr,
            teacher=fp32.to(device), kd_alpha=args.kd_alpha, kd_T=args.kd_T)
        fp32 = fp32.cpu()
        _, q_acc = evaluate(q, test_loader, crit, device)

    # ---- real packed model: accuracy must match the fake-quant model
    q = q.cpu()
    packed = export_packed(q)
    pmodel = build_packed_model(packed, model_fn).to(device)
    _, packed_acc = evaluate(pmodel, test_loader, crit, device)
    pmodel = pmodel.cpu()

    sizes = size_report(fp32, packed)
    acts = profile_activations(q)
    assert resident_bytes(pmodel) == packed_nbytes(packed) == sizes["compressed_total_bytes"]

    row = dict(w_bits=wb, a_bits=ab, prune=args.prune_amount, qat_epochs=args.qat_epochs,
               dw_bits=args.dw_bits, mse_clip=not args.no_mse_clip, kd_alpha=args.kd_alpha,
               per_channel=not args.per_tensor, act_calib=args.act_calib, first_last_bits=args.first_last_bits,
               fp32_acc=round(fp32_acc, 2), ptq_acc=round(ptq_acc, 2), quant_acc=round(q_acc, 2),
               packed_acc=round(packed_acc, 2), acc_drop=round(fp32_acc - packed_acc, 2),
               achieved_prune=round(sparsity, 4),
               **{k: round(v, 4) if isinstance(v, float) else v for k, v in sizes.items()},
               **{k: round(v, 4) if isinstance(v, float) else v for k, v in acts.items()})
    print("\n".join(f"  {k:40s}: {v}" for k, v in row.items()))

    os.makedirs(os.path.dirname(args.results_csv) or ".", exist_ok=True)
    new = not os.path.exists(args.results_csv)
    with open(args.results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    tag = f"w{wb}_a{ab}_p{args.prune_amount}_qat{args.qat_epochs}" + (f"_dw{args.dw_bits}" if args.dw_bits else "")
    save_json({"summary": row, "layers": layer_table(q)}, os.path.join(CFG["results_dir"], f"run_{tag}.json"))
    if args.save_packed:
        torch.save(packed, os.path.join(CFG["ckpt_dir"], f"packed_{tag}.pt"))

    if run is not None:
        run.name = tag
        run.log(row)
        for k, v in row.items():
            run.summary[k] = v
        run.finish()


if __name__ == "__main__":
    main()
