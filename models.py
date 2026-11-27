import torch.nn as nn
import torch.nn.functional as F

from batch_norm import BatchNormLayer
from binary_connect import BinaryConv2d, BinaryLinear


def _binary_kwargs(cfg):
    return dict(binary=cfg["binary"], stochastic=cfg["stochastic"],
                H=cfg["H"], W_LR_scale=cfg["W_LR_scale"])


def mlp(cfg, num_inputs=28 * 28, num_classes=10):
    """MNIST: n_hidden_layers x (Dense -> BN -> ReLU -> Dropout), then Dense -> BN.
    Layers have no bias: batch normalization cancels it anyway."""
    bc = _binary_kwargs(cfg)
    layers = [nn.Dropout(cfg["dropout_in"])]

    for _ in range(cfg["n_hidden_layers"]):
        layers += [
            BinaryLinear(num_inputs, cfg["num_units"], **bc),
            BatchNormLayer(cfg["num_units"], cfg["epsilon"], cfg["alpha"], F.relu),
            nn.Dropout(cfg["dropout_hidden"]),
        ]
        num_inputs = cfg["num_units"]

    layers += [
        BinaryLinear(num_inputs, num_classes, **bc),
        BatchNormLayer(num_classes, cfg["epsilon"], cfg["alpha"]),
    ]
    return nn.Sequential(*layers)


def cnn(cfg, in_channels=3, image_size=32, num_classes=10):
    """CIFAR-10 / SVHN: three stages of (Conv -> BN -> ReLU -> Conv -> MaxPool -> BN -> ReLU),
    then two Dense -> BN -> ReLU and a final Dense -> BN."""
    bc = _binary_kwargs(cfg)
    eps, alpha = cfg["epsilon"], cfg["alpha"]
    layers = []

    for f in cfg["filters"]:
        layers += [
            BinaryConv2d(in_channels, f, 3, padding=1, **bc),
            BatchNormLayer(f, eps, alpha, F.relu),
            BinaryConv2d(f, f, 3, padding=1, **bc),
            nn.MaxPool2d(2),
            BatchNormLayer(f, eps, alpha, F.relu),
        ]
        in_channels = f
        image_size //= 2

    num_inputs = in_channels * image_size * image_size
    for _ in range(2):
        layers += [
            BinaryLinear(num_inputs, cfg["num_units"], **bc),
            BatchNormLayer(cfg["num_units"], eps, alpha, F.relu),
        ]
        num_inputs = cfg["num_units"]

    layers += [
        BinaryLinear(num_inputs, num_classes, **bc),
        BatchNormLayer(num_classes, eps, alpha),
    ]
    return nn.Sequential(*layers)


def build_model(dataset, cfg):
    if dataset == "mnist":
        return mlp(cfg)
    return cnn(cfg)
