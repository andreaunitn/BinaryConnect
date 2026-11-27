import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def hard_sigmoid(x):
    return torch.clamp((x + 1.) / 2., 0, 1)


class _Binarize(torch.autograd.Function):
    """Forward: binarize W to {-H, +H}.
    Backward: straight-through estimator, the gradient w.r.t. the binary
    weights Wb is applied unchanged to the real-valued weights W."""

    @staticmethod
    def forward(ctx, W, H, stochastic):
        # [-1,1] -> [0,1]
        Wb = hard_sigmoid(W / H)

        if stochastic:
            # Stochastic BinaryConnect
            Wb = torch.bernoulli(Wb)
        else:
            # Deterministic BinaryConnect (round to nearest).
            # floor(x + .5) rounds 0.5 up like Theano's T.round
            # (torch.round would round half to even).
            Wb = torch.floor(Wb + 0.5)

        # 0 or 1 -> -H or +H
        return (2. * Wb - 1.) * H

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


def binarization(W, H, binary=True, deterministic=False, stochastic=False):
    """deterministic == True <-> test-time <-> inference-time.
    With stochastic BinaryConnect, test-time uses the real-valued weights."""
    if not binary or (deterministic and stochastic):
        return W
    return _Binarize.apply(W, H, stochastic)


def _glorot(num_inputs, num_units):
    return float(np.sqrt(1.5 / (num_inputs + num_units)))


class _BinaryMixin:
    """Shared setup of the binary layers."""

    def _setup_binary(self, binary, stochastic, H, W_LR_scale, num_inputs, num_units):
        self.binary = binary
        self.stochastic = stochastic

        # (-H, +H) are the two binary values
        self.H = _glorot(num_inputs, num_units) if H == "Glorot" else float(H)

        # "Glorot" means we are using the coefficients from Glorot's paper
        if W_LR_scale == "Glorot":
            self.W_LR_scale = 1. / _glorot(num_inputs, num_units)
        else:
            self.W_LR_scale = float(W_LR_scale)

        if binary:
            nn.init.uniform_(self.weight, -self.H, self.H)
        else:
            nn.init.xavier_uniform_(self.weight)  # Lasagne's default
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def binary_weight(self):
        return binarization(self.weight, self.H, self.binary,
                            deterministic=not self.training,
                            stochastic=self.stochastic)

    def extra_repr(self):
        return super().extra_repr() + (
            f", binary={self.binary}, stochastic={self.stochastic}, "
            f"H={self.H:.4g}, W_LR_scale={self.W_LR_scale:.4g}")


class BinaryLinear(_BinaryMixin, nn.Linear):
    """Fully connected layer with BinaryConnect weights.
    Like Lasagne's DenseLayer, it flattens all trailing input dimensions."""

    def __init__(self, in_features, out_features, binary=True, stochastic=True,
                 H=1., W_LR_scale="Glorot", bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self._setup_binary(binary, stochastic, H, W_LR_scale,
                           num_inputs=in_features, num_units=out_features)

    def forward(self, input):
        return F.linear(input.flatten(1), self.binary_weight(), self.bias)


class BinaryConv2d(_BinaryMixin, nn.Conv2d):
    """2D convolution with BinaryConnect weights."""

    def __init__(self, in_channels, out_channels, kernel_size, binary=True, stochastic=True,
                 H=1., W_LR_scale="Glorot", bias=False, **kwargs):
        super().__init__(in_channels, out_channels, kernel_size, bias=bias, **kwargs)
        kernel_area = int(np.prod(self.kernel_size))
        # theoretically, I should divide num_units by the pool_shape
        self._setup_binary(binary, stochastic, H, W_LR_scale,
                           num_inputs=kernel_area * in_channels,
                           num_units=kernel_area * out_channels)

    def forward(self, input):
        return self._conv_forward(input, self.binary_weight(), self.bias)


def binary_layers(model):
    return [m for m in model.modules()
            if isinstance(m, (BinaryLinear, BinaryConv2d)) and m.binary]


def make_optimizer(model, LR):
    """Adam where each binary weight tensor gets its own learning rate
    LR * W_LR_scale and every other parameter gets LR."""
    groups = []
    binary_ids = set()

    for layer in binary_layers(model):
        groups.append({"params": [layer.weight], "lr": LR * layer.W_LR_scale,
                       "W_LR_scale": layer.W_LR_scale})
        binary_ids.add(id(layer.weight))

    others = [p for p in model.parameters() if p.requires_grad and id(p) not in binary_ids]
    if others:
        groups.append({"params": others, "lr": LR, "W_LR_scale": 1.})

    return torch.optim.Adam(groups)


def set_learning_rate(optimizer, LR):
    for group in optimizer.param_groups:
        group["lr"] = LR * group["W_LR_scale"]


@torch.no_grad()
def clip_weights(model):
    """Clips the real-valued binary weights to [-H, H] after each update."""
    for layer in binary_layers(model):
        layer.weight.clamp_(-layer.H, layer.H)
