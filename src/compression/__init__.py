"""Hand-written compression toolkit (no torch.quantization / torch.nn.utils.prune / external libs).

Pipeline:  BN folding -> (optional) global magnitude pruning -> per-channel symmetric weight
quantisation + per-tensor asymmetric activation quantisation -> calibration -> (optional) QAT
-> bit-packing into uint8 buffers -> packed in-memory inference model.
"""
from .bn_fold import fold_bn                                       # noqa: F401
from .quantizers import WeightQuantizer, ActQuantizer             # noqa: F401
from .quant_layers import QuantConv2d, QuantLinear, quant_layers  # noqa: F401
from .apply import quantize_model, calibrate                      # noqa: F401
from .pruning import global_magnitude_prune                       # noqa: F401
from .packing import export_packed, build_packed_model, packed_nbytes  # noqa: F401
from .size_estimator import size_report                           # noqa: F401
from .activation_profiler import profile_activations              # noqa: F401
