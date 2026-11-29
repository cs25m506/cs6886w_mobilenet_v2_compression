# MobileNet-v2 on CIFAR-10 + Model Compression — CS6886W Assignment 2

**Course:** CS6886W · Systems Engineering for Deep Learning
**Assignment:** A2 — Train MobileNet-v2 on CIFAR-10, then compress weights **and** activations with a self-written method
**Tracking:** All runs logged to Weights & Biases — project `CS6886W-A2-MobileNetV2-CIFAR10`

## 📋 Table of Contents
- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [MobileNet-v2 (CIFAR) Architecture](#mobilenet-v2-cifar-architecture)
- [Compression Method](#compression-method)
- [Installation — Local](#installation--local)
- [Running on Google Colab](#running-on-google-colab)
- [Experiments](#experiments)
  - [Q1 — Baseline](#q1--baseline)
  - [Q2 — Compression implementation](#q2--compression-implementation)
  - [Q3 — Compression sweep + W&B Parallel Coordinates](#q3--compression-sweep--wb-parallel-coordinates)
  - [Q4 — Compression analysis / best model](#q4--compression-analysis--best-model)
  - [Q5 — Reproducibility](#q5--reproducibility)
- [Accuracy-oriented improvements (v2)](#accuracy-oriented-improvements-v2)
- [Results](#results)
- [Project Configuration](#project-configuration)

## Overview
1. **Q1** trains a CIFAR-adapted MobileNet-v2 (2.24 M parameters, 8.66 MiB FP32 in memory).
2. **Q2** implements a configurable compression pipeline **from scratch**. It does not use `torch.quantization`, `torch.ao`, `torch.nn.utils.prune` or any other compression library:
   BN folding → global magnitude pruning (optional) → per-channel weight quantisation + per-tensor activation quantisation → calibration → optional QAT (STE) → **bit-packing into `uint8` buffers**.
3. The compressed model is **re-built from the packed buffers** (`PackedConv2d` / `PackedLinear`). Only those buffers stay resident, so the reported size is the real **in-memory** size (`sum(buffer.nbytes)`), not the file size. The test accuracy is measured again on this packed model.
4. **Q3/Q4** sweep the weight bit-width, activation bit-width and pruning ratio (14 runs; 24 with the W&B sweep), then log the results to W&B for the Parallel Coordinates chart.

## Repository Structure
```
mobilenetv2-cifar10-compression/
│
├── train.py                      ← Q1: train FP32 baseline
├── test.py                       ← Q2-Q4: compress + evaluate + size accounting (template CLI)
├── evaluate.py                   ← evaluate FP32 checkpoint or packed compressed model
├── requirements.txt
├── .gitignore / .gitattributes
│
├── src/
│   ├── model.py                  ← MobileNet-v2 (CIFAR strides)
│   ├── dataset.py                ← CIFAR-10 pipeline, augmentation, calibration loader
│   ├── engine.py                 ← train_one_epoch / evaluate
│   ├── optimizer_factory.py      ← SGD/Adam(W) + warm-up cosine schedule
│   ├── utils.py                  ← set_seed, checkpoints, curves
│   └── compression/
│       ├── bn_fold.py            ← Conv+BN folding
│       ├── quantizers.py         ← WeightQuantizer / ActQuantizer (+ STE)
│       ├── quant_layers.py       ← QuantConv2d / QuantLinear
│       ├── pruning.py            ← global magnitude pruning (masks)
│       ├── apply.py              ← model conversion, exceptions, calibration
│       ├── packing.py            ← bit-packing, PackedConv2d/Linear, resident_bytes
│       ├── size_estimator.py     ← baseline vs compressed bytes (incl. overheads)
│       └── activation_profiler.py← activation compression measurement
│
├── configs/base_config.py        ← single source of truth for defaults
├── scripts/
│   ├── run_q1_baseline.sh        ← 1 run  — FP32 baseline
│   ├── run_q3_sweep.sh           ← 14 runs — bit-width / pruning sweep
│   ├── sweep_q3.yaml             ← 24-run native W&B grid sweep (alternative)
│   ├── run_q4_best.sh            ← best configuration + packed re-evaluation
│   ├── plot_parallel.py          ← offline parallel-coordinates plot
│   ├── select_best.py            ← best CR within an accuracy-drop budget
│   └── analytic_sizes.py         ← torch-free cross-check of all size numbers
├── notebooks/CS6886W_A2.ipynb    ← Colab-ready notebook (Q1–Q5)
├── report/REPORT.md              ← answers to Q1–Q5 (copy into the PDF)
├── checkpoints/                  ← .pth / packed .pt (git-ignored)
└── results/                      ← CSV, JSON, curves, plots
```

## MobileNet-v2 (CIFAR) Architecture
```
Input 3×32×32
 ├─ Conv3×3(3→32, s=1) → BN → ReLU6                       [32×32]   (ImageNet: s=2)
 ├─ IR t=1 c=16  n=1 s=1                                   [32×32]
 ├─ IR t=6 c=24  n=2 s=1                                   [32×32]   (ImageNet: s=2)
 ├─ IR t=6 c=32  n=3 s=2                                   [16×16]
 ├─ IR t=6 c=64  n=4 s=2                                   [ 8×8 ]
 ├─ IR t=6 c=96  n=3 s=1                                   [ 8×8 ]
 ├─ IR t=6 c=160 n=3 s=2                                   [ 4×4 ]
 ├─ IR t=6 c=320 n=1 s=1                                   [ 4×4 ]
 ├─ Conv1×1(320→1280) → BN → ReLU6
 ├─ AdaptiveAvgPool(1) → Dropout(0.2) → Linear(1280→10)
IR = 1×1 expand → BN → ReLU6 → 3×3 depthwise → BN → ReLU6 → 1×1 project → BN (+ residual if s=1, cin=cout)
```
The model has 2,236,682 parameters (2,202,560 conv/linear weights) across 52 convs, 52 BNs and 1 FC.

## Compression Method
| Stage | What | Stored in memory |
|---|---|---|
| BN folding | `W' = W·γ/σ`, `b' = β + (b−μ)·γ/σ` | 1 FP32 bias / out-channel (BN removed) |
| Pruning (optional) | global unstructured magnitude; skips depthwise, first, last | 1-bit bitmap + codes of kept weights (used only if smaller than dense) |
| Weight quant | symmetric, signed, **per-output-channel**, `b_w ∈ {2..8}` | `⌈N·b_w/8⌉` bytes + 1 FP32 scale / channel |
| Activation quant | asymmetric, unsigned, **per-tensor**, `b_a ∈ {4..8}`, percentile (99.99 %) or min-max calibration on 4096 train images | 2 FP32 (scale, zero-point) / layer |
| Exceptions | first conv + classifier kept at ≥ 8 bit (`--first_last_bits`) | — |
| QAT (optional) | STE fine-tuning, frozen activation ranges, fixed masks | — |

## Installation — Local
```bash
git clone https://github.com/<your-id>/mobilenetv2-cifar10-compression.git
cd mobilenetv2-cifar10-compression
python -m venv .venv && source .venv/bin/activate      # Python 3.10
pip install -r requirements.txt
wandb login
```
Tested environment: Python 3.10, PyTorch 2.3.1, torchvision 0.18.1, CUDA 12.1 (any single GPU ≥ 8 GB).

## Running on Google Colab
Open `notebooks/CS6886W_A2.ipynb` in Colab and select **Runtime → GPU**, then run all the cells.

## Experiments
All scripts use **seed 42** (`--seed`). Add `--deterministic` for bit-exact cuDNN, which is slower.

### Q1 — Baseline
```bash
bash scripts/run_q1_baseline.sh
# == python train.py --epochs 200 --batch_size 128 --lr 0.1 --weight_decay 5e-4 --dropout 0.2 --seed 42 --wandb
```
This writes `checkpoints/mobilenetv2_cifar10_fp32.pth`, `results/baseline_curves.png` and `results/baseline_history.json`.

### Q2 — Compression implementation
```bash
python test.py --weight_quant_bits 8 --activation_quant_bits 8           # template interface
python test.py --weight_quant_bits 4 --activation_quant_bits 8 --prune_amount 0.5 --qat_epochs 10
```

### Q3 — Compression sweep + W&B Parallel Coordinates
```bash
bash scripts/run_q3_sweep.sh 5          # 17 configs, 5 QAT epochs each  (use 0 for pure PTQ)
# or: wandb sweep scripts/sweep_q3.yaml && wandb agent <entity>/<project>/<id>
```
In W&B, open the project and choose **Add panel → Parallel coordinates**. Use these columns: `weight_quant_bits`, `activation_quant_bits`, `prune_amount`, `compressed_model_mb`, `model_compression_ratio`, `packed_acc`.
An offline copy of the chart is saved to `results/parallel_coordinates.png`.

### Q4 — Compression analysis / best model
```bash
W=4 A=8 P=0.5 Q=15 DW=8 bash scripts/run_q4_best.sh
python scripts/select_best.py --max_drop 1.0
python scripts/analytic_sizes.py --w 4 --a 8 --prune 0.5     # cross-check sizes without torch
```

### Q5 — Reproducibility
Training, compression and evaluation are kept in separate modules (see the structure above). The default settings live in `configs/base_config.py`, and the dependency versions are pinned in `requirements.txt`.

## Accuracy-oriented improvements (v2)
| Feature | Flag | Why |
|---|---|---|
| Validation-based checkpoint selection | `train.py --val_size 5000` (default) | A seeded 45k/5k split is used; the best epoch is chosen on val and **test is reported once**, so the test set is not used for model selection |
| MSE-optimal per-channel weight clipping | on by default (`--no_mse_clip` turns it off) | A grid search over 26 clip ratios in [0.5, 1] per channel minimises ‖W − Q(W)‖²; this matters most at ≤ 4 bit |
| Depthwise mixed precision | `--dw_bits 8` | Depthwise weights are only 2.9 % of all weights but the most sensitive ones; the cost is −0.3× CR (9.27× → 8.98×) |
| Knowledge-distillation QAT | `--kd_alpha 0.7 --kd_T 4` (active when `--qat_epochs > 0`) | The FP32 model is the teacher, and the quantised student matches its soft logits |

| Config | Model MiB | Model CR | Weight CR |
|---|---|---|---|
| w4/a8/p0.5 + dw8 | 0.965 | 8.98× | 9.34× |
| w3/a8/p0.5 + dw8 | 0.838 | 10.34× | 10.88× |
| w4/a8/p0.7 + dw8 | 0.762 | 11.37× | 12.06× |

## Results
`test.py` adds one row per run to `results/compression_results.csv`. Copy the final numbers into `report/REPORT.md`.

| w bits | a bits | prune | model MiB | model CR | weight CR | act CR | acc (%) |
|---|---|---|---|---|---|---|---|
| 32 (FP32) | 32 | 0 | 8.663 | 1.00× | 1.00× | 1.00× | _run Q1_ |
| 8 | 8 | 0 | 2.231 | 3.88× | 3.88× | 4.00× | _run_ |
| 4 | 8 | 0 | 1.187 | 7.30× | 7.49× | 4.00× | _run_ |
| 4 | 8 | 0.5 | 0.934 | 9.27× | 9.67× | 4.00× | _run_ |
| 4 | 8 | 0.7 | 0.731 | 11.84× | 12.62× | 4.00× | _run_ |

## Project Configuration
| Key | Default |
|---|---|
| seed | 42 |
| epochs / batch | 200 / 128 |
| optimiser | SGD-Nesterov, momentum 0.9, lr 0.1, wd 5e-4 (no wd on BN/bias) |
| schedule | 5-epoch linear warm-up + cosine (per-iteration) |
| regularisation | label smoothing 0.1, dropout 0.2, RandomErasing p=0.5 |
| calibration | 32 × 128 train images, percentile 99.99 |
