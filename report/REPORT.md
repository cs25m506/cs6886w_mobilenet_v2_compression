# CS6886W — Assignment 2: MobileNet-v2 on CIFAR-10 + Compression

**GitHub:** `https://github.com/<your-id>/mobilenetv2-cifar10-compression`  ·  **W&B:** project `CS6886W-A2-MobileNetV2-CIFAR10`

> **How to use this report:** every number marked ⟨RUN⟩ comes from your own runs. Copy it from `results/baseline_history.json` and `results/compression_results.csv`.
> Every size and compression ratio below is **exact and deterministic** because it depends only on the architecture and the bit-widths. You can reproduce each one with `python scripts/analytic_sizes.py`, and `test.py` asserts that it equals the packed model's resident bytes.

---

## Summary (required items)
| Item | Value |
|---|---|
| Accuracy without compression (FP32) | ⟨RUN⟩ % (this recipe typically reaches ~94 %) |
| Baseline in-memory size (params + BN buffers, FP32) | 9,083,592 B = **8.663 MiB** |
| Storage overheads (best config, w4/a8/p0.5) | 402,536 B (bitmap 265,584 + scales 68,264 + bias 68,264 + act q-params 424) |
| Best model compression ratio (in memory) | **9.27×** (w4/a8, 50 % prune) — or 11.84× for w4/a8/p0.7 if its accuracy stays within your budget |
| Best weight compression ratio (incl. scales + bitmap) | **9.67×** (w4/p0.5) · 12.62× (w4/p0.7) · 14.00× (w2, accuracy usually collapses) |
| Best activation compression ratio | **4.00×** at 8 bit · 5.33× at 6 bit · 7.97× at 4 bit |
| W&B Parallel Coordinates chart | screenshot from the W&B project + `results/parallel_coordinates.png` |
| Final approximated model size after compression | **0.934 MiB** (979,480 B) for w4/a8/p0.5 |

---

## Question 1 — Training Baseline

### (a) Data preparation
- **Split:** the official CIFAR-10 train set (50 k images) is used for training and the test set (10 k) for evaluation. The 4,096 calibration images are drawn from the *train* set, so the test set is never used for calibration.
- **Normalisation:** per-channel mean `(0.4914, 0.4822, 0.4465)` and std `(0.2470, 0.2435, 0.2616)`.
- **Train transforms:**
  1. `RandomCrop(32, padding=4, reflect)`
  2. `RandomHorizontalFlip()`
  3. `ToTensor`
  4. `Normalize`
  5. `RandomErasing(p=0.5, scale=0.02–0.15)`, which works like Cutout
  6. `AutoAugment(CIFAR10)` is available but off by default (`--autoaugment`).
- **Test transforms:** `ToTensor` → `Normalize` only.

### (b) Model configuration and training strategy
- **Architecture:** MobileNet-v2 with width multiplier 1.0, inverted residuals (t = 6), ReLU6 and linear bottlenecks.
- **CIFAR changes:** the stem stride and the stride of the c=24 stage are both changed from 2 to 1, so the 32×32 input is not shrunk to 1×1. The feature-map path is 32→32→16→8→4.
- **Head:** 1280-channel 1×1 conv, global average pooling, Dropout 0.2, then FC 10.
- **BatchNorm:** after every conv; momentum 0.1, eps 1e-5. Weight init is Kaiming (fan-out).
- **Size:** 2,236,682 parameters.
- **Optimiser:** SGD with Nesterov momentum 0.9, lr 0.1, batch 128, weight decay 5e-4 on conv/FC weights only (none on BN or bias).
- **LR schedule:** 5-epoch linear warm-up, then per-iteration cosine decay to 0.
- **Training length:** 200 epochs with AMP (mixed precision).
- **Regularisation:** label smoothing 0.1, dropout 0.2, RandomErasing and weight decay.
- **Checkpointing:** a seeded 45k/5k train/val split is used. The best epoch is chosen on **val**, and its test accuracy is the one reported.

### (c) Results
- **Final test top-1:** ⟨RUN⟩ %.
- **Best test top-1:** ⟨RUN⟩ % at epoch ⟨RUN⟩.
- **Curves:** insert `results/baseline_curves.png` (loss and accuracy for train/test).

**Failure modes (check these against your curves and confusion matrix):**
- **Fine-grained confusions:** most errors are cat↔dog, and to a lesser extent bird↔deer↔airplane and automobile↔truck, because these classes look alike at 32×32.
- **Instability without warm-up:** with lr 0.1 and no warm-up, the BN statistics of the depthwise layers are unstable in the first epochs and the loss can spike. The 5-epoch warm-up removes this.
- **Overfitting without augmentation:** the train/test gap grows when augmentation is removed; RandomErasing and label smoothing reduce it.
- **Too-aggressive downsampling:** the ImageNet strides (32→1) lose about 5–8 pp of accuracy, which is why the stride changes in (b) are needed.
- **Hard to quantise:** depthwise kernels have widely different per-channel ranges. This matters in Q2, where it is the reason for per-channel scales.

---

## Question 2 — Compression Implementation

### (a) Method and design choices
All of the code below is our own (`src/compression/`); no compression API is used.

1. **BN folding:** `W' = W·γ/√(σ²+ε)` and `b' = β + (b−μ)·γ/√(σ²+ε)`.
   - This removes 52 BN layers (4 tensors + an int64 counter each) and replaces them with one FP32 bias per channel.
   - Folding before quantisation means the quantiser sees the weights that inference actually uses.
2. **Global magnitude pruning (optional, `--prune_amount`):** one global threshold is set on |w| across all eligible layers, and a binary mask is kept fixed during QAT.
3. **Weight quantisation:** symmetric, signed and per-output-channel.
   - `s_c = max|W_c| / (2^(b−1)−1)` and `q = clamp(round(W/s_c), ±(2^(b−1)−1))`.
   - Symmetric means no zero-point needs to be stored, and pruned zeros stay exactly zero.
   - Per-channel scales are essential for depthwise layers, whose channel ranges differ by more than 10×.
4. **Activation quantisation:** asymmetric, unsigned and per-tensor, applied to the input of every conv/FC.
   - `s = (max−min)/(2^b−1)`, `z = round(−min/s)`.
   - The calibration range is the 99.99th percentile (EMA over 32 batches). This clips rare outliers and wastes fewer levels than plain min-max.
   - The range is widened to include 0, so zero padding is exact.
   - Asymmetric suits post-ReLU6 inputs (≥ 0) and still handles the signed inputs (the input image and residual-block outputs).
5. **QAT (optional):** fine-tuning with the straight-through estimator (STE), lr 1e-3 cosine, activation ranges frozen.
   - The loss is knowledge distillation from the FP32 teacher: `0.7·T²·KL(T=4) + 0.3·CE`.
   - This recovers most of the accuracy lost at 4 bits and below.
5b. **MSE-optimal clipping:** a per-channel grid search over clip ratios in [0.5, 1] that minimises ‖W−Q(W)‖².
5c. **Depthwise mixed precision (`--dw_bits 8`):** the 64 k depthwise weights stay at 8 bits while all other layers use 4 bits.
6. **Bit-packing (this is where the memory saving is real):**
   - The integer codes are packed LSB-first into `uint8` tensors.
   - Pruned layers use a 1-bit bitmap plus codes for the kept weights, but only when this is smaller than the dense format.
   - `PackedConv2d` / `PackedLinear` keep only these buffers resident and de-quantise one layer at a time in `forward`.
   - Test accuracy is re-measured on this packed model, and `resident_bytes(packed_model)` is checked to be exactly equal to the reported size.
7. **Configurable through the CLI:** `--weight_quant_bits`, `--activation_quant_bits`, `--per_tensor`, `--act_calib {minmax,percentile}`, `--first_last_bits`, `--prune_amount`, `--prune_depthwise`, `--qat_epochs`.

### (b) Where it is applied in MobileNet-v2
- **Quantised layers:** all 53 weight layers.
  - Stem conv (1)
  - 17 IR blocks: 16 expand 1×1, 17 depthwise 3×3 and 17 project 1×1
  - Head 1×1 conv (1)
  - FC (1)
- **Exceptions:**
  - The first conv and the FC are kept at ≥ 8-bit weights and activations. Together they are 13,664 weights, or 0.62 %.
  - Depthwise convs, the first layer and the last layer are **not pruned**. Depthwise convs are 64,224 weights (2.9 %) and very sensitive, because each channel has only 9 weights.
- **Not quantised:** biases (FP32, folded), the residual additions and the average-pool output (the pooled tensor feeds the FC's 8-bit input quantiser).

### (c) Storage overheads (included in all sizes)
| Overhead | Count | Bytes |
|---|---|---|
| Per-channel weight scales (FP32) | 17,066 output channels | 68,264 |
| Folded biases (FP32) | 17,066 | 68,264 |
| Activation scale + zero-point (2×FP32) | 53 quantisers | 424 |
| Sparsity bitmap (only when pruned) | 2,124,672 eligible weights | 265,584 |
| **Total (dense / pruned)** | | **136,952 / 402,536** |

Shapes and strides are Python metadata (a few hundred bytes) and are not counted. Baseline: 8,810,240 B of conv/FC weights + 273,312 B of BN parameters and buffers + 40 B of FC bias = 9,083,592 B.

---

## Question 3 — Compression Results
Run `bash scripts/run_q3_sweep.sh <QAT_EPOCHS>` (17 runs, ≥ 8 required). The sizes below are exact; fill in the accuracy columns from `results/compression_results.csv`.

| # | w | a | prune | Model MiB | Model CR | Weight CR | Act CR | PTQ acc | QAT acc |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 8 | 0 | 2.231 | 3.88× | 3.88× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 2 | 6 | 8 | 0 | 1.709 | 5.07× | 5.11× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 3 | 4 | 8 | 0 | 1.187 | 7.30× | 7.49× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 4 | 3 | 8 | 0 | 0.926 | 9.35× | 9.76× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 5 | 2 | 8 | 0 | 0.666 | 13.02× | 14.00× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 6 | 8 | 6 | 0 | 2.231 | 3.88× | 3.88× | 5.33× | ⟨RUN⟩ | ⟨RUN⟩ |
| 7 | 6 | 6 | 0 | 1.709 | 5.07× | 5.11× | 5.33× | ⟨RUN⟩ | ⟨RUN⟩ |
| 8 | 4 | 6 | 0 | 1.187 | 7.30× | 7.49× | 5.33× | ⟨RUN⟩ | ⟨RUN⟩ |
| 9 | 8 | 4 | 0 | 2.231 | 3.88× | 3.88× | 7.97× | ⟨RUN⟩ | ⟨RUN⟩ |
| 10 | 4 | 4 | 0 | 1.187 | 7.30× | 7.49× | 7.97× | ⟨RUN⟩ | ⟨RUN⟩ |
| 11 | 8 | 8 | 0.5 | 1.471 | 5.89× | 5.98× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 12 | 4 | 8 | 0.5 | 0.934 | 9.27× | 9.67× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 13 | 4 | 6 | 0.5 | 0.934 | 9.27× | 9.67× | 5.33× | ⟨RUN⟩ | ⟨RUN⟩ |
| 14 | 4 | 8 | 0.7 | 0.731 | 11.84× | 12.62× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 15 | 4 (dw8) | 8 | 0.5 | 0.965 | 8.98× | 9.34× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 16 | 3 (dw8) | 8 | 0.5 | 0.838 | 10.34× | 10.88× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |
| 17 | 4 (dw8) | 8 | 0.7 | 0.762 | 11.37× | 12.06× | 4.00× | ⟨RUN⟩ | ⟨RUN⟩ |

**Notes:**
- The model-size column depends only on the weight bits and pruning, because activations are transient and are not part of the stored model.
- Insert the **W&B Parallel Coordinates** screenshot here. Use the axes `weight_quant_bits → activation_quant_bits → prune_amount → compressed_model_mb → model_compression_ratio → packed_acc`.

**Typical trends to confirm in your runs:**
- 8/8 PTQ is within about 0.3 pp of FP32.
- 6-bit is near-lossless.
- 4-bit weights need per-channel scales plus QAT.
- 4-bit activations hurt more than 4-bit weights in MobileNet-v2, because of the depthwise layers.
- 2-bit usually collapses without long QAT.
- 50 % pruning with QAT costs little.

---

## Question 4 — Compression Analysis
- **(a) Weight compression ratio:** FP32 conv/FC weights (8,810,240 B) divided by (packed codes + bitmap + per-channel scales).
  - w8 = 3.88×, w4 = 7.49×.
  - **w4 + 50 % pruning = 8,810,240 / (576,944 + 265,584 + 68,264) = 9.67×**; w4 + 70 % pruning = 12.62×.
  - Pick the highest ratio whose accuracy is within your budget; `scripts/select_best.py` does this.
- **(b) Activation compression ratio, and how it was measured:**
  - **Measurement:** forward pre-hooks on every quantised layer record the per-sample size of the input feature map for one 3×32×32 image.
  - **Totals:** 53 tensors with 1,623,808 elements in total, which is 6,343 KB in FP32.
  - **Compressed cost:** `numel·b_a + 64 bit` per tensor.
  - **Ratios:** 8-bit gives 1,586 KB (**4.00×**), 6-bit gives 5.33× and 4-bit gives 7.97×.
  - **Peak:** the largest single tensor is the 144×32×32 depthwise input, 576 KB in FP32 versus 144 KB at 8 bits.
- **(c) Model compression ratio (in memory):** 9,083,592 B / compressed bytes. This is **9.27×** for w4/a8/p0.5 and 3.88× for w8/a8.
- **(d) Accuracy of the best model:** ⟨RUN⟩ % from the packed model (drop of ⟨RUN⟩ pp versus FP32).
- **(e) Final approximated model size:** **0.934 MiB** (979,480 B; 0.98 MB decimal) for w4/a8/p0.5.

---

## Question 5 — Reproducibility & Repository
- **(a) Modular code:**
  - Training: `train.py`, `src/engine.py`
  - Evaluation: `evaluate.py`
  - Compression: `test.py` and `src/compression/*`, one concern per file, each with docstrings
  - Defaults: `configs/base_config.py`
- **(b) README:**
  - Exact commands for each question.
  - Environment: Python 3.10, PyTorch 2.3.1, torchvision 0.18.1, CUDA 12.1.
  - Dependency versions pinned in `requirements.txt`.
  - Seed 42, set through `set_seed` (random, numpy, torch, CUDA, the DataLoader generator and worker seeds), with `--deterministic` for bit-exact cuDNN.
- **(c) GitHub link:** `https://github.com/<your-id>/mobilenetv2-cifar10-compression`
