#!/usr/bin/env bash
# Q1: FP32 MobileNet-v2 baseline (200 epochs, SGD-Nesterov, warm-up + cosine, label smoothing)
set -e
python train.py --epochs 200 --batch_size 128 --lr 0.1 --weight_decay 5e-4 \
  --dropout 0.2 --width_mult 1.0 --seed 42 --wandb "$@"
python evaluate.py --ckpt checkpoints/mobilenetv2_cifar10_fp32.pth
