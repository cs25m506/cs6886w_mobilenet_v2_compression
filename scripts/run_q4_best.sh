#!/usr/bin/env bash
# Q4: best configuration -- w4 (depthwise 8-bit) / a8, 50 % pruning, 15 epochs QAT with FP32-teacher distillation
# (edit after looking at results/compression_results.csv), then re-evaluate from packed buffers.
set -e
W=${W:-4}; A=${A:-8}; P=${P:-0.5}; Q=${Q:-15}; DW=${DW:-8}
python test.py --weight_quant_bits $W --activation_quant_bits $A --prune_amount $P \
  --dw_bits $DW --qat_epochs $Q --kd_alpha 0.7 --kd_T 4 --save_packed --wandb
SUFFIX=$([ "$DW" != "0" ] && echo "_dw${DW}")
python evaluate.py --packed checkpoints/packed_w${W}_a${A}_p${P}_qat${Q}${SUFFIX}.pt
