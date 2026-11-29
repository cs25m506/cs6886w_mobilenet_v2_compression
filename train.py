"""Q1 -- train the FP32 MobileNet-v2 baseline on CIFAR-10.

Example:
    python train.py --epochs 200 --batch_size 128 --lr 0.1 --wandb
"""
import argparse
import os
import time

import torch
import torch.nn as nn

from configs import CFG
from src.dataset import get_loaders, get_train_val_test_loaders
from src.engine import evaluate, train_one_epoch
from src.model import build_model
from src.optimizer_factory import build_optimizer, build_warmup_cosine
from src.utils import count_params, get_device, plot_curves, save_checkpoint, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train MobileNet-v2 on CIFAR-10 (FP32 baseline)")
    a = p.add_argument
    a("--data_dir", default=CFG["data_dir"]); a("--num_workers", type=int, default=CFG["num_workers"])
    a("--epochs", type=int, default=CFG["epochs"]); a("--batch_size", type=int, default=CFG["batch_size"])
    a("--optimizer", default=CFG["optimizer"]); a("--lr", type=float, default=CFG["lr"])
    a("--momentum", type=float, default=CFG["momentum"]); a("--weight_decay", type=float, default=CFG["weight_decay"])
    a("--no_nesterov", action="store_true"); a("--warmup_epochs", type=int, default=CFG["warmup_epochs"])
    a("--label_smoothing", type=float, default=CFG["label_smoothing"])
    a("--width_mult", type=float, default=CFG["width_mult"]); a("--dropout", type=float, default=CFG["dropout"])
    a("--autoaugment", action="store_true"); a("--no_random_erasing", action="store_true")
    a("--no_amp", action="store_true")
    a("--val_size", type=int, default=5000, help="held-out train images for checkpoint selection (0 = select on test)")
    a("--seed", type=int, default=CFG["seed"]); a("--deterministic", action="store_true")
    a("--ckpt", default=os.path.join(CFG["ckpt_dir"], "mobilenetv2_cifar10_fp32.pth"))
    a("--results_dir", default=CFG["results_dir"])
    a("--wandb", action="store_true"); a("--wandb_project", default=CFG["wandb_project"])
    a("--run_name", default="baseline_fp32")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed, args.deterministic)
    device = get_device()
    if args.val_size > 0:
        train_loader, val_loader, test_loader = get_train_val_test_loaders(
            args.data_dir, args.batch_size, args.num_workers, args.autoaugment, not args.no_random_erasing,
            args.seed, args.val_size)
    else:
        train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers,
                                                args.autoaugment, not args.no_random_erasing, args.seed)
        val_loader = test_loader
    model = build_model(10, args.width_mult, args.dropout).to(device)
    print(f"MobileNet-v2 (CIFAR) params: {count_params(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    test_criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(args.optimizer, model, args.lr, args.weight_decay, args.momentum,
                                not args.no_nesterov)
    steps = len(train_loader)
    scheduler = build_warmup_cosine(optimizer, args.epochs * steps, args.warmup_epochs * steps)
    scaler = torch.cuda.amp.GradScaler() if (device.type == "cuda" and not args.no_amp) else None

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args))

    hist = {k: [] for k in ("train_loss", "train_acc", "test_loss", "test_acc", "lr", "val_acc")}
    best, best_test = 0.0, 0.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, scheduler)
        vl, va = evaluate(model, test_loader, test_criterion, device)
        _, sel = evaluate(model, val_loader, test_criterion, device) if args.val_size > 0 else (vl, va)
        lr = optimizer.param_groups[0]["lr"]
        for k, v in zip(hist, (tl, ta, vl, va, lr, sel)):
            hist[k].append(v)
        if sel > best:                       # select on validation, never on test
            best, best_test = sel, va
            save_checkpoint(args.ckpt, model, {"epoch": ep, "val_acc": sel, "test_acc": va, "args": vars(args)})
        print(f"[{ep:3d}/{args.epochs}] train {tl:.3f}/{ta:.2f}%  val {sel:.2f}%  test {vl:.3f}/{va:.2f}%  "
              f"best-val {best:.2f}% (test@best {best_test:.2f}%)  lr {lr:.4f}  {time.time() - t0:.0f}s")
        if run:
            run.log(dict(epoch=ep, train_loss=tl, train_acc=ta, test_loss=vl, test_acc=va, val_acc=sel,
                         lr=lr, best_val=best, test_at_best=best_test))

    os.makedirs(args.results_dir, exist_ok=True)
    save_json({"history": hist, "best_val_acc": best, "test_acc_at_best_val": best_test, "final_test_acc": hist["test_acc"][-1],
               "args": vars(args)}, os.path.join(args.results_dir, "baseline_history.json"))
    plot_curves(hist, os.path.join(args.results_dir, "baseline_curves.png"))
    print(f"Best val {best:.2f}% -> reported test top-1 {best_test:.2f}%  | checkpoint -> {args.ckpt}")
    if run:
        run.summary["test_acc_at_best_val"] = best_test
        run.log({"curves": wandb.Image(os.path.join(args.results_dir, "baseline_curves.png"))})
        run.finish()


if __name__ == "__main__":
    main()
