"""Offline parallel-coordinates plot (backup for the W&B chart) from results CSV."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLS = ["w_bits", "a_bits", "prune", "compressed_model_mb", "model_compression_ratio",
        "act_compression_ratio", "packed_acc"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/compression_results.csv")
    p.add_argument("--out", default="results/parallel_coordinates.png")
    a = p.parse_args()
    df = pd.read_csv(a.csv)[COLS].astype(float)
    lo, hi = df.min(), df.max()
    norm = (df - lo) / (hi - lo).replace(0, 1)
    cmap = plt.get_cmap("viridis")
    acc = norm["packed_acc"]
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(COLS))
    for i in range(len(df)):
        ax.plot(x, norm.iloc[i].values, color=cmap(acc.iloc[i]), alpha=0.85, lw=1.6)
    for j, c in enumerate(COLS):
        ax.axvline(j, color="grey", lw=0.8)
        ax.text(j, 1.03, f"{hi[c]:.3g}", ha="center", fontsize=8)
        ax.text(j, -0.07, f"{lo[c]:.3g}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(COLS, rotation=15); ax.set_yticks([])
    ax.set_ylim(-0.1, 1.1)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo["packed_acc"], hi["packed_acc"]))
    fig.colorbar(sm, ax=ax, label="test accuracy (%)")
    ax.set_title("MobileNet-v2 / CIFAR-10 compression sweep")
    fig.tight_layout(); fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
