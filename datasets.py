import numpy as np
import torch
import torch.nn.functional as F

NUM_CLASSES = 10

def hinge_targets(labels, num_classes=NUM_CLASSES):
    """Integer labels -> one-hot in {-1, +1}, as needed by the squared hinge loss."""
    return 2. * F.one_hot(labels, num_classes).float() - 1.

def load_mnist(data_dir, device, cfg):
    from torchvision.datasets import MNIST

    train = MNIST(data_dir, train=True, download=True)
    test = MNIST(data_dir, train=False, download=True)

    def prepare(images, labels):
        # bc01 format, values in [0, 1]
        X = images.float().div(255.).unsqueeze(1)
        return X.to(device), labels.to(device)

    return {
        "train": prepare(train.data[:50000], train.targets[:50000]),
        "val": prepare(train.data[50000:], train.targets[50000:]),
        "test": prepare(test.data, test.targets),
        "transform": None,
    }

def global_contrast_normalize(X, scale=1., min_divisor=1e-8):
    """Pylearn2's global_contrast_normalize with its defaults (subtract_mean=True,
    use_std=False, sqrt_bias=0): each example is centered and rescaled to an
    L2 norm of `scale`. X: (N, features) float tensor."""
    X = X - X.mean(dim=1, keepdim=True)
    normalizers = X.pow(2).sum(dim=1, keepdim=True).sqrt() / scale
    normalizers = torch.where(normalizers < min_divisor, torch.ones_like(normalizers), normalizers)
    return X / normalizers


def fit_zca(X, filter_bias=0.1):
    """Pylearn2's ZCA with its defaults. X: (N, features) float32 tensor.
    Returns (mean, P) such that the whitened data is (X - mean) @ P."""
    mean = X.mean(dim=0)
    Xc = X - mean
    covariance = (Xc.T @ Xc).double() / X.shape[0]
    covariance += filter_bias * torch.eye(X.shape[1], dtype=torch.float64, device=X.device)
    eigs, eigv = torch.linalg.eigh(covariance.cpu())
    P = (eigv * (1.0 / eigs.sqrt())) @ eigv.T
    return mean, P.float().to(X.device)


def load_cifar10(data_dir, device, cfg):
    from torchvision.datasets import CIFAR10

    train = CIFAR10(data_dir, train=True, download=True)
    test = CIFAR10(data_dir, train=False, download=True)

    def flat(images):
        # (N, 32, 32, 3) uint8 -> (N, 3072) in c01 order, like the original pickles
        return torch.from_numpy(images).permute(0, 3, 1, 2).reshape(len(images), -1).float().to(device)

    X_train = global_contrast_normalize(flat(train.data), scale=55.)
    X_test = global_contrast_normalize(flat(test.data), scale=55.)

    mean, P = fit_zca(X_train)
    X_train = ((X_train - mean) @ P).reshape(-1, 3, 32, 32)
    X_test = ((X_test - mean) @ P).reshape(-1, 3, 32, 32)

    y_train = torch.tensor(train.targets, device=device)
    y_test = torch.tensor(test.targets, device=device)

    n = cfg.get("train_set_size", 45000)
    return {
        "train": (X_train[:n], y_train[:n]),
        "val": (X_train[45000:], y_train[45000:]),
        "test": (X_test, y_test),
        "transform": None,
    }

def _gaussian_filter(kernel_size=7, sigma=2.):
    """Pylearn2's gaussian_filter: normalized 2D gaussian."""
    mid = kernel_size // 2
    r = torch.arange(kernel_size, dtype=torch.float32) - mid
    g = torch.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2. * sigma ** 2))
    return g / g.sum()


def lecun_lcn(x, kernel_size=7, threshold=1e-4):
    """Pylearn2's lecun_lcn, applied to every channel. x: (N, C, H, W)."""
    C = x.shape[1]
    k = _gaussian_filter(kernel_size).to(x.device).expand(C, 1, kernel_size, kernel_size)
    pad = kernel_size // 2
    # for each pixel, remove the (gaussian weighted) mean of its neighborhood
    centered = x - F.conv2d(x, k, padding=pad, groups=C)
    # scale down the norm of the neighborhood if it is bigger than the image average
    # (as in Pylearn2, the norm is computed on x, not on the centered x)
    denom = F.conv2d(x * x, k, padding=pad, groups=C).sqrt()
    per_img_mean = denom.mean(dim=(2, 3), keepdim=True)
    divisor = torch.maximum(per_img_mean, denom).clamp_min(threshold)
    return centered / divisor


def svhn_transform(x):
    """uint8 batch (N, 3, 32, 32) -> GCN + LCN float batch."""
    n = x.shape[0]
    x = global_contrast_normalize(x.reshape(n, -1).float()).reshape(n, 3, 32, 32)
    return lecun_lcn(x)


def _split_validation(labels, per_class, rng):
    """Class balanced validation indices, same procedure as Pylearn2's
    split_train_valid (classes are visited in the .mat order 1..10, where 10 is the digit 0)."""
    valid = []
    for c in list(range(1, 10)) + [0]:
        index = np.nonzero(labels == c)[0]
        rng.shuffle(index)
        valid.append(index[:per_class])
    valid = np.sort(np.concatenate(valid))
    train = np.setdiff1d(np.arange(len(labels)), valid)
    return train, valid


def load_svhn(data_dir, device, cfg):
    from torchvision.datasets import SVHN  # needs scipy to read the .mat files

    train = SVHN(data_dir, split="train", download=True)
    extra = SVHN(data_dir, split="extra", download=True)
    test = SVHN(data_dir, split="test", download=True)

    rng = np.random.RandomState(322)
    train_idx, valid_idx = _split_validation(train.labels, 400, rng)
    extra_idx, valid_extra_idx = _split_validation(extra.labels, 200, rng)

    def to_device(X, y):
        return torch.from_numpy(np.ascontiguousarray(X)).to(device), torch.from_numpy(y).long().to(device)

    X_train = np.concatenate((train.data[train_idx], extra.data[extra_idx]))
    y_train = np.concatenate((train.labels[train_idx], extra.labels[extra_idx]))
    X_val = np.concatenate((train.data[valid_idx], extra.data[valid_extra_idx]))
    y_val = np.concatenate((train.labels[valid_idx], extra.labels[valid_extra_idx]))
    del extra

    return {
        "train": to_device(X_train, y_train),
        "val": to_device(X_val, y_val),
        "test": to_device(test.data, test.labels),
        "transform": svhn_transform,
    }

LOADERS = {"mnist": load_mnist, "cifar10": load_cifar10, "svhn": load_svhn}

def load_dataset(name, data_dir, device, cfg):
    return LOADERS[name](data_dir, device, cfg)
