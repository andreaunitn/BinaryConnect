import numpy as np

from batch_norm import BatchNormLayer
from binary_connect import BinaryLinear


def fold_mlp(model):
    """Returns a list of (Wb, a, b) numpy arrays, one per layer.
    Wb has shape (inputs, outputs) so that the layer computes x . W."""
    layers = [m for m in model.modules() if isinstance(m, (BinaryLinear, BatchNormLayer))]
    if not layers or any(not isinstance(m, BinaryLinear) for m in layers[0::2]) \
            or any(not isinstance(m, BatchNormLayer) for m in layers[1::2]) or len(layers) % 2:
        raise ValueError("folding only supports MLPs made of BinaryLinear -> BatchNormLayer pairs")

    parameters = []
    for dense, bn in zip(layers[0::2], layers[1::2]):
        if not dense.binary:
            raise ValueError("the model was not trained with BinaryConnect (binary=False)")

        W = dense.weight.detach().cpu().numpy().T
        mean = bn.mean.cpu().numpy()
        std = bn.std.cpu().numpy()
        beta = bn.beta.detach().cpu().numpy()
        gamma = bn.gamma.detach().cpu().numpy()

        # W >= 0 -> +H, W < 0 -> -H (same as the deterministic binarization)
        Wb = W >= 0
        scale = gamma / (std + bn.epsilon)
        a = scale * dense.H
        b = beta - scale * mean
        if dense.bias is not None:
            b = b + scale * dense.bias.detach().cpu().numpy()
        parameters.append((Wb, a.astype(np.float32), b.astype(np.float32)))

    return parameters


def save_parameters(path, parameters):
    arrays = {}
    for i, (Wb, a, b) in enumerate(parameters):
        arrays[f"W{i}"], arrays[f"a{i}"], arrays[f"b{i}"] = Wb, a, b
    np.savez(path, **arrays)


def load_parameters(path):
    with np.load(path) as f:
        n = len(f.files) // 3
        return [(f[f"W{i}"], f[f"a{i}"], f[f"b{i}"]) for i in range(n)]


def fixed_point(x, NOB=12, NOIB=6, SIGN=True):
    """Rounds x to a fixed point format.
    NOB = total number of bits, sign included.
    NOIB = number of (integer) bits, positioned before the (fixed) point."""
    power = 2. ** (NOB - SIGN - NOIB)
    max_value = ((2. ** (NOB - SIGN)) - 1) / power

    # rounding (or flooring)
    value = np.round(x * power) / power
    # value = np.floor(x * power) / power

    # Saturation arithmetic
    # You may want to try out clockwork arithmetic instead
    if SIGN:
        return np.clip(value, -max_value, max_value)
    return np.clip(value, 0, max_value)


def forward(parameters, x):
    """Float inference with binary weights. x: (N, inputs). Returns the outputs."""
    n_layers = len(parameters)
    for i, (Wb, a, b) in enumerate(parameters):
        W = 2. * Wb - 1.
        # scaled weighted sum
        y = a * np.dot(x, W) + b
        # ReLU activation function (except for the output layer)
        if i < n_layers - 1:
            y = np.maximum(0., y)
        x = y
    return x


def forward_fixed_point(parameters, x, NOB=12, NOIB=6):
    """Same as forward() with every value rounded to fixed point."""
    fp = lambda v: fixed_point(v, NOB, NOIB)
    x = fp(x)
    n_layers = len(parameters)
    for i, (Wb, a, b) in enumerate(parameters):
        W = 2. * Wb - 1.
        a = fp(a)
        b = fp(b / (a + 1e-9))
        # We assume there is sufficient depth to this adder to ignore other clippings.
        y = fp(np.dot(x, W) + b)
        # ReLU (except for the output layer). The renormalization by a is done
        # here to avoid having a multiplier in each 'core'.
        if i < n_layers - 1:
            y = fp(np.maximum(0., y * a))
        x = y
    return x


def error_rate(outputs, labels):
    return np.mean(np.argmax(outputs, axis=1) != labels) * 100
