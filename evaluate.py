"""Evaluate either the FP32 checkpoint or a bit-packed compressed model.

    python evaluate.py --ckpt checkpoints/mobilenetv2_cifar10_fp32.pth
    python evaluate.py --packed checkpoints/packed_w4_a8_p0.0.pt
"""
import argparse

import torch
import torch.nn as nn

from configs import CFG
from src.compression.packing import build_packed_model, packed_nbytes, resident_bytes
from src.dataset import get_loaders
from src.engine import evaluate
from src.model import build_model
from src.utils import get_device, load_checkpoint, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="./checkpoints/mobilenetv2_cifar10_fp32.pth")
    p.add_argument("--packed", default=None, help="path to a packed compressed model (.pt)")
    p.add_argument("--data_dir", default=CFG["data_dir"]); p.add_argument("--width_mult", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=CFG["seed"])
    args = p.parse_args()
    set_seed(args.seed)
    device = get_device()
    _, test_loader = get_loaders(args.data_dir, 128, 2, seed=args.seed)
    if args.packed:
        packed = torch.load(args.packed, map_location="cpu")
        model = build_packed_model(packed, lambda: build_model(10, args.width_mult)).to(device)
        print(f"packed tensors: {packed_nbytes(packed) / 2**20:.4f} MiB | "
              f"resident module memory: {resident_bytes(model) / 2**20:.4f} MiB")
    else:
        model = build_model(10, args.width_mult).to(device)
        load_checkpoint(args.ckpt, model, device)
        print(f"FP32 resident memory: {resident_bytes(model) / 2**20:.4f} MiB")
    _, acc = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    print(f"Test top-1 accuracy: {acc:.2f}%")


if __name__ == "__main__":
    main()
