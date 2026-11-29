# MobileNet-v2 Compression on CIFAR-10 — CS6886W Assignment 2

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![W&B](https://img.shields.io/badge/Weights_&_Biases-FFBE00?logo=weightsandbiases&logoColor=black)](https://wandb.ai/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cs25m506/mobilenetv2-cifar10-compression/blob/main/notebooks/CS6886W_A2.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Course:** CS6886W · Systems Engineering for Deep Learning  
> **Assignment:** A2 — Training MobileNet-v2 on CIFAR-10 and compressing weights & activations (in-memory size)  
> **Tracking:** All runs logged to [Weights & Biases](https://wandb.ai/) — project `CS6886W-A2-MobileNetV2-CIFAR10`

---

## 📋 Table of Contents

1. [Overview](#-overview)
2. [Repository Structure](#-repository-structure)
3. [MobileNet-v2 Architecture](#-mobilenet-v2-architecture)
4. [Compression Method](#-compression-method)
5. [Installation — Local](#-installation--local)
6. [Running on Google Colab](#-running-on-google-colab)
7. [Experiments](#-experiments)
   - [Q1 — Baseline](#q1--baseline)
   - [Q2 — Compression Implementation](#q2--compression-implementation)
   - [Q3 — Compression Sweep](#q3--compression-sweep)
   - [Q4 — Compression Analysis](#q4--compression-analysis)
   - [Q5 — Reproducibility](#q5--reproducibility)
8. [W&B Dashboard & Plots](#-wb-dashboard--plots)
9. [Results](#-results)
10. [Project Configuration](#-project-configuration)

---

## 🔍 Overview

This repository trains a CIFAR-adapted **MobileNet-v2** on **CIFAR-10** and then applies a **self-written compression pipeline** to reduce the model's **in-memory (RAM/VRAM) size** while retaining accuracy. No compression API is used — no `torch.quantization`, `torch.ao` or `torch.nn.utils.prune`.

| Stage | Technique |
|---|---|
| BN folding | Conv + BatchNorm merged into one conv with bias |
| Pruning (optional) | Global unstructured magnitude pruning with masks |
| Weight quantisation | Symmetric, per-output-channel, 2–8 bit, MSE-optimal clipping |
| Activation quantisation | Asymmetric, per-tensor, 4–8 bit, percentile calibration |
| Mixed precision | First/last layers ≥ 8 bit; depthwise optionally 8 bit (`--dw_bits`) |
| QAT (optional) | Straight-through estimator + FP32-teacher distillation |
| Bit-packing | Codes packed into `uint8` buffers; model is rebuilt from these buffers and re-evaluated |

Sizes are measured on the **packed model itself**, so a smaller file alone (e.g. Huffman coding) would not count — only memory actually saved does.

---

## 📁 Repository Structure

```
mobilenetv2-cifar10-compression/
│
├── train.py                      ← Q1: FP32 baseline training
├── test.py                       ← Q2–Q4: compress + evaluate (template CLI)
├── evaluate.py                   ← evaluate FP32 .pth or packed compressed .pt
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── model.py                  ← MobileNet-v2 (CIFAR strides)
│   ├── dataset.py                ← CIFAR-10 pipeline + augmentation + 45k/5k split
│   ├── engine.py                 ← train_one_epoch / evaluate helpers
│   ├── optimizer_factory.py      ← SGD / Adam(W) + warm-up cosine schedule
│   ├── utils.py                  ← set_seed, checkpointing, get_device, curves
│   └── compression/
│       ├── bn_fold.py            ← Conv + BN folding
│       ├── quantizers.py         ← weight / activation quantisers (+ STE, MSE clip)
│       ├── quant_layers.py       ← QuantConv2d / QuantLinear
│       ├── pruning.py            ← global magnitude pruning
│       ├── apply.py              ← model conversion, exceptions, calibration
│       ├── packing.py            ← bit-packing + packed inference layers
│       ├── size_estimator.py     ← baseline vs compressed bytes (incl. overheads)
│       └── activation_profiler.py← activation compression measurement
│
├── configs/
│   ├── __init__.py
│   └── base_config.py            ← single source of truth for defaults
│
├── scripts/
│   ├── run_q1_baseline.sh        ← 1 run   — FP32 baseline
│   ├── run_q3_sweep.sh           ← 17 runs — bit-width / pruning sweep
│   ├── sweep_q3.yaml             ← 48-run native W&B grid (alternative)
│   ├── run_q4_best.sh            ← best config + packed re-evaluation
│   ├── plot_parallel.py          ← offline parallel-coordinates plot
│   ├── select_best.py            ← best compression within an accuracy budget
│   └── analytic_sizes.py         ← torch-free size cross-check
│
├── notebooks/
│   └── CS6886W_A2.ipynb          ← Colab-ready notebook (all Q1–Q5)
│
├── report/REPORT.md              ← written answers for the PDF
├── checkpoints/                  ← .pth / packed .pt (git-ignored)
└── results/                      ← CSV, JSON, curves, plots
```

---

## 🏗 MobileNet-v2 Architecture

```
Input (3 × 32 × 32)
│
├─ Stem: Conv2d(3 → 32, 3×3, s=1) → BN → ReLU6        [32×32]   (ImageNet: s=2)
│
├─ Inverted Residual stages (t = expansion, c = out, n = repeats, s = stride)
│   ├─ t=1  c=16   n=1  s=1                           [32×32]
│   ├─ t=6  c=24   n=2  s=1                           [32×32]   (ImageNet: s=2)
│   ├─ t=6  c=32   n=3  s=2                           [16×16]
│   ├─ t=6  c=64   n=4  s=2                           [ 8×8 ]
│   ├─ t=6  c=96   n=3  s=1                           [ 8×8 ]
│   ├─ t=6  c=160  n=3  s=2                           [ 4×4 ]
│   └─ t=6  c=320  n=1  s=1                           [ 4×4 ]
│
├─ Conv2d(320 → 1280, 1×1) → BN → ReLU6
│
└─ Classifier
    └─ AdaptiveAvgPool(1) → Dropout(0.2) → Linear(1280 → 10)

IR block = 1×1 expand → BN → ReLU6 → 3×3 depthwise → BN → ReLU6 → 1×1 project → BN
           (+ residual when s=1 and c_in = c_out)
```

**Size:** 2,236,682 parameters · 53 weight layers (52 conv + 1 FC) · **8.663 MiB** FP32 in memory.

---

## 🗜 Compression Method

| Component | What is stored in memory |
|---|---|
| Weight codes | `⌈N·b_w/8⌉` bytes per layer (bit-packed `uint8`) |
| Per-channel weight scales | 1 × FP32 per output channel (17,066 total) |
| Folded biases | 1 × FP32 per output channel (17,066 total) |
| Activation scale + zero-point | 2 × FP32 per quantised layer (53 total) |
| Sparsity bitmap (when pruned) | 1 bit per eligible weight — used only if smaller than dense |

**Exceptions:** the first conv and the FC are kept at ≥ 8 bit. Depthwise layers and the first/last layers are never pruned.

---

## 💻 Installation — Local

### 1. Clone the repo

```bash
git clone https://github.com/<YOUR_USERNAME>/mobilenetv2-cifar10-compression.git
cd mobilenetv2-cifar10-compression
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` pins:

```
torch==2.3.1
torchvision==0.18.1
numpy==1.26.4
matplotlib==3.8.4
pandas==2.2.2
wandb==0.17.5
```

### 4. Set your W&B API key

```bash
export WANDB_API_KEY="your_key_here"   # get it from https://wandb.ai/authorize
wandb login                            # or run this interactively
```

---

## ☁️ Running on Google Colab

> **All experiments can be run entirely in Google Colab — no local GPU required.**  
> The companion notebook at `notebooks/CS6886W_A2.ipynb` drives every step.

---

### Step 1 — Create a W&B Account & get your API key

1. Go to [https://wandb.ai/](https://wandb.ai/) and sign up (free).
2. Navigate to **[https://wandb.ai/authorize](https://wandb.ai/authorize)**.
3. Copy your personal API key (a 40-character string like `abc123...`).
4. Keep this tab open — you will need the key in **Step 2**.

---

### Step 2 — Store the key as a Colab Secret

Using **Colab Secrets** means your key is never printed or stored in the notebook:

1. In Colab, click the 🔑 **key icon** in the left sidebar → "Secrets".
2. Click **+ Add new secret**.
3. Set **Name** = `WANDB_API_KEY` and **Value** = your 40-character key.
4. Toggle **"Notebook access"** ON.

---

### Step 3 — Open the Notebook

**Option A — Open directly from GitHub (recommended)**

Click the badge at the top of this README:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<YOUR_USERNAME>/mobilenetv2-cifar10-compression/blob/main/notebooks/CS6886W_A2.ipynb)

**Option B — Upload manually**

1. Download `notebooks/CS6886W_A2.ipynb` from this repo.
2. Go to [https://colab.research.google.com/](https://colab.research.google.com/).
3. **File → Upload notebook** → select the downloaded `.ipynb`.

---

### Step 4 — Enable GPU Runtime

1. In Colab: **Runtime → Change runtime type**.
2. Set **Hardware accelerator** = `T4 GPU` (free) or `A100` (Colab Pro).
3. Click **Save**.

Verify GPU is active by running:

```python
import torch
print(torch.cuda.is_available())          # True
print(torch.cuda.get_device_name(0))      # Tesla T4  (or similar)
```

---

### Step 5 — Mount Google Drive (optional but recommended)

Mounting Drive means your checkpoints and results survive Colab disconnections:

```python
from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE_DIR = '/content/drive/MyDrive/CS6886W_A2'
os.makedirs(f'{DRIVE_DIR}/checkpoints', exist_ok=True)
os.makedirs(f'{DRIVE_DIR}/results', exist_ok=True)
print("Drive ready:", DRIVE_DIR)
```

---

### Step 6 — Clone Repo & Install Dependencies

Run this cell at the top of the notebook (Cell 1):

```python
# Clone repo
%cd /content
!git clone https://github.com/<YOUR_USERNAME>/mobilenetv2-cifar10-compression.git
%cd /content/mobilenetv2-cifar10-compression

# Install dependencies
!pip install -q wandb pandas matplotlib plotly

# Colab has only 2 CPU cores
!sed -i 's/num_workers=4/num_workers=2/' configs/base_config.py

# If Drive was mounted in Step 5, store checkpoints/ and results/ on Drive
import os
if os.path.isdir('/content/drive/MyDrive/CS6886W_A2'):
    !rm -rf checkpoints results
    !ln -s /content/drive/MyDrive/CS6886W_A2/checkpoints checkpoints
    !ln -s /content/drive/MyDrive/CS6886W_A2/results results
    print("checkpoints/ and results/ -> Google Drive")

# Verify
import torch, wandb
print(f"PyTorch : {torch.__version__}")
print(f"W&B     : {wandb.__version__}")
print(f"GPU     : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")
```

---

### Step 7 — Login to W&B using Colab Secrets

Run this cell (Cell 2 — do **not** paste the key directly into code):

```python
import os
from google.colab import userdata

# Read from Colab Secrets — key is never printed
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")

import wandb
wandb.login(key=os.environ["WANDB_API_KEY"])
print("W&B login successful ✓")
```

> **Fallback** (if Secrets are unavailable): replace with  
> `os.environ["WANDB_API_KEY"] = "paste_your_key_here"` — but **do not commit this to git**.

Set your W&B identity once (used by all subsequent runs):

```python
WANDB_ENTITY  = "<your_wandb_username>"      # ← replace with yours
WANDB_PROJECT = "CS6886W-A2-MobileNetV2-CIFAR10"
os.environ["WANDB_ENTITY"] = WANDB_ENTITY     # picked up by wandb.init in every script
```

---

### Step 8 — Run All Experiments

#### Q1 — Baseline (≈ 1–1.5 hrs on T4 for 100 epochs)

```python
!python train.py \
    --epochs        100   \
    --batch_size    128   \
    --lr            0.1   \
    --weight_decay  5e-4  \
    --dropout       0.2   \
    --seed          42    \
    --wandb --wandb_project {WANDB_PROJECT} \
    --run_name      "Q1_baseline_fp32"

!python evaluate.py --ckpt checkpoints/mobilenetv2_cifar10_fp32.pth
```

Expected final output (format):
```
[100/100] train 0.xxx/xx.xx%  val xx.xx%  test 0.xxx/xx.xx%  best-val xx.xx% (test@best xx.xx%)  lr 0.0000
Best val xx.xx% -> reported test top-1 xx.xx%  | checkpoint -> ./checkpoints/mobilenetv2_cifar10_fp32.pth
```

> Use `--epochs 200` for the full recipe.

---

#### Q2 — Compression implementation (single run, template interface)

```python
!python test.py --weight_quant_bits 8 --activation_quant_bits 8 \
    --wandb --wandb_project {WANDB_PROJECT}
```

The script folds BN, quantises, calibrates, bit-packs, **rebuilds the model from the packed buffers**, re-evaluates it, and prints the full size breakdown (payload, scales, bias, activation params, bitmap).

---

#### Q3 — Compression sweep (17 runs; ≈ 30–40 min on T4 with `QAT_EPOCHS = 0`)

```python
configs = [
    # (w_bits, a_bits, prune, dw_bits)
    (8, 8, 0.0, 0), (6, 8, 0.0, 0), (4, 8, 0.0, 0), (3, 8, 0.0, 0), (2, 8, 0.0, 0),
    (8, 6, 0.0, 0), (6, 6, 0.0, 0), (4, 6, 0.0, 0), (8, 4, 0.0, 0), (4, 4, 0.0, 0),
    (8, 8, 0.5, 0), (4, 8, 0.5, 0), (4, 6, 0.5, 0), (4, 8, 0.7, 0),
    (4, 8, 0.5, 8), (3, 8, 0.5, 8), (4, 8, 0.7, 8),
]
QAT_EPOCHS = 0          # 0 = post-training only (fast); 5 = better accuracy

for w, a, p, dw in configs:
    print(f"\n{'='*50}\nQ3 — w={w} a={a} prune={p} dw={dw}\n{'='*50}")
    !python test.py \
        --weight_quant_bits     {w}  \
        --activation_quant_bits {a}  \
        --prune_amount          {p}  \
        --dw_bits               {dw} \
        --qat_epochs            {QAT_EPOCHS} \
        --save_packed \
        --wandb --wandb_project {WANDB_PROJECT}
```

> Equivalent one-liner: `!bash scripts/run_q3_sweep.sh 0`

---

#### Q4 — Best configuration (≈ 20–30 min on T4)

```python
!python test.py \
    --weight_quant_bits     4   \
    --activation_quant_bits 8   \
    --prune_amount          0.5 \
    --dw_bits               8   \
    --qat_epochs            10  \
    --kd_alpha 0.7 --kd_T 4     \
    --save_packed \
    --wandb --wandb_project {WANDB_PROJECT}

# Re-evaluate purely from the bit-packed buffers
!python evaluate.py --packed checkpoints/packed_w4_a8_p0.5_qat10_dw8.pt

# Pick the most compressed run within 1 pp of FP32
!python scripts/select_best.py --max_drop 1.0

# Torch-free cross-check of the sizes
!python scripts/analytic_sizes.py --w 4 --a 8 --prune 0.5 --dw_bits 8
```

---

#### Q3/Q4 — Fetch results & generate plots

```python
import wandb
import pandas as pd
import plotly.express as px

api  = wandb.Api()
runs = api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}")

records = []
for r in runs:
    s = r.summary
    if "packed_acc" not in s:          # skip the baseline run
        continue
    records.append({
        "name":               r.name,
        "w_bits":             s.get("w_bits"),
        "a_bits":             s.get("a_bits"),
        "dw_bits":            s.get("dw_bits"),
        "prune":              s.get("prune"),
        "packed_acc":         s.get("packed_acc"),
        "acc_drop":           s.get("acc_drop"),
        "model_mb":           s.get("compressed_model_mb"),
        "model_cr":           s.get("model_compression_ratio"),
        "weight_cr":          s.get("weight_compression_ratio"),
        "act_cr":             s.get("act_compression_ratio"),
    })

df = pd.DataFrame(records).sort_values("model_cr", ascending=False)
print(df.to_string(index=False))

# ── Plot 1: Parallel coordinates (Q3) ──────────────────────────────────────
fig = px.parallel_coordinates(
    df, dimensions=["w_bits", "a_bits", "prune", "model_mb", "model_cr", "packed_acc"],
    color="packed_acc", color_continuous_scale=px.colors.sequential.Viridis,
    title="Q3 Compression Sweep — Parallel Coordinates")
fig.show()

# ── Plot 2: Accuracy vs model compression ratio (Q4) ───────────────────────
fig2 = px.scatter(df, x="model_cr", y="packed_acc", color="a_bits", symbol="prune",
                  hover_name="name", title="Q4 Accuracy vs Model Compression Ratio",
                  labels={"model_cr": "Model CR (×)", "packed_acc": "Test Acc (%)"})
fig2.show()

# ── Plot 3: Accuracy vs weight bit-width ────────────────────────────────────
q = df[(df["prune"] == 0) & (df["dw_bits"] == 0)].sort_values("w_bits")
fig3 = px.line(q, x="w_bits", y="packed_acc", color="a_bits", markers=True,
               title="Accuracy vs Weight Bit-width (no pruning)")
fig3.show()
```

---

#### Q5 — Reproducibility

```python
import torch, torchvision, platform
print("python", platform.python_version(), "| torch", torch.__version__,
      "| torchvision", torchvision.__version__, "| CUDA", torch.version.cuda)
```

All scripts use **seed 42** (`--seed`), which seeds `random`, `numpy`, `torch` and CUDA, plus the DataLoader generator and worker seeds. Add `--deterministic` for bit-exact cuDNN, which is slower.

---

## 📊 W&B Dashboard & Plots

1. Open `https://wandb.ai/<WANDB_ENTITY>/CS6886W-A2-MobileNetV2-CIFAR10`.
2. **Add panel → Parallel coordinates** with axes  
   `weight_quant_bits → activation_quant_bits → prune_amount → compressed_model_mb → model_compression_ratio → packed_acc`.
3. Take a screenshot for the PDF. An offline copy is also saved to `results/parallel_coordinates.png`.

---

## 📈 Results

Sizes are exact; fill in the accuracy column from `results/compression_results.csv`.

| Config (w / a / prune) | Model MiB | Model CR | Weight CR | Act CR | Test Acc (%) |
|---|---|---|---|---|---|
| FP32 baseline | 8.663 | 1.00× | 1.00× | 1.00× | _run Q1_ |
| 8 / 8 / 0 | 2.231 | 3.88× | 3.88× | 4.00× | _run_ |
| 4 / 8 / 0 | 1.187 | 7.30× | 7.49× | 4.00× | _run_ |
| 4 / 8 / 0.5 | 0.934 | 9.27× | 9.67× | 4.00× | _run_ |
| 4 (dw 8) / 8 / 0.5 | 0.965 | 8.98× | 9.34× | 4.00× | _run_ |
| 4 / 8 / 0.7 | 0.731 | 11.84× | 12.62× | 4.00× | _run_ |

Activation CR is measured on the input feature maps of every conv/FC layer for one 3×32×32 image (1,623,808 elements; 6,343 KB in FP32).

---

## ⚙️ Project Configuration

| Key | Default |
|---|---|
| seed | 42 |
| epochs / batch size | 200 / 128 |
| optimiser | SGD-Nesterov, momentum 0.9, lr 0.1, weight decay 5e-4 (none on BN/bias) |
| LR schedule | 5-epoch linear warm-up + per-iteration cosine |
| regularisation | label smoothing 0.1, dropout 0.2, RandomErasing p=0.5 |
| data split | 45k train / 5k val (seeded); test reported at best val |
| calibration | 32 × 128 train images, 99.99th percentile |
| QAT | lr 1e-3 cosine, distillation α=0.7, T=4 |

---
<p align="center">
  Made with ❤️ for CS6886W · Systems Engineering for Deep Learning
</p>
