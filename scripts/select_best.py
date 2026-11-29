"""Pick the highest model-compression-ratio run whose accuracy drop <= --max_drop (pp)."""
import argparse

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/compression_results.csv")
p.add_argument("--max_drop", type=float, default=1.0)
a = p.parse_args()
df = pd.read_csv(a.csv)
cols = ["w_bits", "a_bits", "prune", "qat_epochs", "packed_acc", "acc_drop", "compressed_model_mb",
        "model_compression_ratio", "weight_compression_ratio", "act_compression_ratio"]
print(df[cols].sort_values("model_compression_ratio", ascending=False).to_string(index=False))
ok = df[df.acc_drop <= a.max_drop]
if ok.empty:
    print(f"\nno run within {a.max_drop} pp of FP32")
else:
    print(f"\nBEST (drop <= {a.max_drop} pp):\n", ok.sort_values("model_compression_ratio").iloc[-1][cols].to_string())
