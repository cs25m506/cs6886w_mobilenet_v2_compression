"""MobileNet-v2 adapted to 32x32 CIFAR-10 inputs.

Differences from the ImageNet torchvision model
(https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py):
  * stem conv stride 2 -> 1   (32x32 input would otherwise collapse too early)
  * 2nd stage (c=24) stride 2 -> 1
  => spatial resolution path 32 -> 32 -> 32 -> 16 -> 8 -> 8 -> 4 -> 4, final 4x4 avg-pool.
Every Conv2d is immediately followed by BatchNorm2d inside an nn.Sequential so the
BN layers can be folded generically by ``src.compression.bn_fold``.
"""
import torch
import torch.nn as nn


def _make_divisible(v, divisor=8, min_value=None):
    """Round channel count to a multiple of ``divisor`` (same rule as torchvision)."""
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    def __init__(self, inp, oup, kernel_size=3, stride=1, groups=1, bn_momentum=0.1, bn_eps=1e-5):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(inp, oup, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(oup, eps=bn_eps, momentum=bn_momentum),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """expand (1x1) -> depthwise (3x3) -> linear projection (1x1), optional residual."""

    def __init__(self, inp, oup, stride, expand_ratio, bn_momentum=0.1, bn_eps=1e-5):
        super().__init__()
        assert stride in (1, 2)
        hidden = int(round(inp * expand_ratio))
        self.use_res_connect = stride == 1 and inp == oup
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden, 1, bn_momentum=bn_momentum, bn_eps=bn_eps))
        layers += [
            ConvBNReLU(hidden, hidden, 3, stride, groups=hidden, bn_momentum=bn_momentum, bn_eps=bn_eps),
            nn.Conv2d(hidden, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup, eps=bn_eps, momentum=bn_momentum),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


# t (expansion), c (out channels), n (repeats), s (first stride)  -- CIFAR strides
CIFAR_SETTING = [
    [1, 16, 1, 1],
    [6, 24, 2, 1],   # stride 2 -> 1 for CIFAR
    [6, 32, 3, 2],
    [6, 64, 4, 2],
    [6, 96, 3, 1],
    [6, 160, 3, 2],
    [6, 320, 1, 1],
]


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=10, width_mult=1.0, dropout=0.2, bn_momentum=0.1, bn_eps=1e-5,
                 round_nearest=8):
        super().__init__()
        input_channel = _make_divisible(32 * width_mult, round_nearest)
        self.last_channel = _make_divisible(1280 * max(1.0, width_mult), round_nearest)
        features = [ConvBNReLU(3, input_channel, 3, stride=1, bn_momentum=bn_momentum, bn_eps=bn_eps)]
        for t, c, n, s in CIFAR_SETTING:
            out_c = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                features.append(InvertedResidual(input_channel, out_c, s if i == 0 else 1, t,
                                                  bn_momentum=bn_momentum, bn_eps=bn_eps))
                input_channel = out_c
        features.append(ConvBNReLU(input_channel, self.last_channel, 1, bn_momentum=bn_momentum, bn_eps=bn_eps))
        self.features = nn.Sequential(*features)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.last_channel, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)


def build_model(num_classes=10, width_mult=1.0, dropout=0.2, bn_momentum=0.1, bn_eps=1e-5):
    return MobileNetV2(num_classes, width_mult, dropout, bn_momentum, bn_eps)
