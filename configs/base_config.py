"""Single source of truth for default hyper-parameters (CS6886W Assignment 2)."""

CFG = dict(
    # ---------------- reproducibility ----------------
    seed=42,
    deterministic=False,          # True -> cudnn.deterministic (slower)
    # ---------------- data ----------------
    data_dir="./data",
    num_workers=4,
    batch_size=128,
    autoaugment=False,            # extra AutoAugment(CIFAR10) policy
    random_erasing=True,          # Cutout-style RandomErasing
    # ---------------- model ----------------
    width_mult=1.0,
    dropout=0.2,
    num_classes=10,
    bn_momentum=0.1,
    bn_eps=1e-5,
    # ---------------- optimisation ----------------
    optimizer="sgd",
    epochs=200,
    lr=0.1,
    momentum=0.9,
    nesterov=True,
    weight_decay=5e-4,            # not applied to BN / bias params
    label_smoothing=0.1,
    warmup_epochs=5,
    amp=True,
    # ---------------- compression ----------------
    weight_quant_bits=8,
    activation_quant_bits=8,
    per_channel=True,
    act_calib="percentile",       # minmax | percentile
    act_percentile=99.99,
    calib_batches=32,
    first_last_bits=8,            # 0 disables the first/last-layer exception
    prune_amount=0.0,
    prune_depthwise=False,
    qat_epochs=0,
    qat_lr=1e-3,
    # ---------------- logging ----------------
    wandb_project="CS6886W-A2-MobileNetV2-CIFAR10",
    ckpt_dir="./checkpoints",
    results_dir="./results",
)
