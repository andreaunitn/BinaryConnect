# BinaryConnect

A PyTorch port of [BinaryConnect](https://github.com/MatthieuCourbariaux/BinaryConnect) by Matthieu Courbariaux,
the code of the paper [BinaryConnect: Training Deep Neural Networks with binary weights during propagations](http://arxiv.org/abs/1511.00363).

During training, the weights are binarized to ±H in the forward and backward passes. The real-valued weights
are kept for the parameter updates and clipped to [-H, H]. Binarization can be deterministic (sign) or stochastic.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.9+, PyTorch, torchvision, NumPy and SciPy (SciPy is only needed for SVHN). A CUDA GPU is strongly recommended.
Datasets are downloaded automatically into `data/`.

## Usage

**Training**

```bash
python train.py mnist            # MLP, deterministic BinaryConnect
python train.py cifar10          # CNN, stochastic BinaryConnect
python train.py svhn             # CNN, stochastic BinaryConnect
```

| Option | Effect |
|---|---|
| `--num-epochs N` | train for N epochs (the LR decay adapts) |
| `--no-binary` | same network with real-valued weights |
| `--stochastic` / `--no-stochastic` | stochastic or deterministic binarization |
| `--output PATH` | checkpoint path (default `checkpoints/<dataset>.pt`) |

The model with the best validation error is saved.

**Testing**

```bash
python test.py checkpoints/mnist.pt                  # validation and test error
python test.py checkpoints/mnist.pt --numpy          # MLP with binary weights, in NumPy
python test.py checkpoints/mnist.pt --fixed-point    # same, in fixed point (--nob 12 --noib 6)
python test.py checkpoints/mnist.pt --export params.npz
```

For the MNIST MLP, each layer and its batch normalization are folded into binary weights `W` and two vectors `a`, `b`,
so that a layer computes `a * (x · W) + b`.

**Slurm cluster**

```bash
sbatch run.sh cifar10            # arguments are passed to train.py, the log goes to logs/
```

## Expected results

Test error reported by the original repository:

| Dataset | Model | BinaryConnect | Test error |
|---|---|---|---|
| MNIST | MLP 3×1280 | deterministic | 1.12% |
| CIFAR-10 | CNN | stochastic | 8.27% |
| SVHN | CNN | stochastic | 2.15% |

With stochastic BinaryConnect, testing uses the real-valued weights, as in the original.

## Project structure

| File | Content |
|---|---|
| `binary_connect.py` | binarization, `BinaryLinear` / `BinaryConv2d` layers, optimizer with per-layer LR scale and weight clipping |
| `batch_norm.py` | batch normalization that matches the original Lasagne layer |
| `models.py` | MLP and CNN architectures |
| `datasets.py` | data loading and preprocessing (GCN, ZCA whitening, local contrast normalization) |
| `config.py` | hyperparameters |
| `train.py` / `test.py` | training and testing |
| `deploy.py` | batch norm folding and NumPy / fixed point inference |
| `run.sh` | Slurm job script |

## Differences from the original

- Theano, Lasagne and Pylearn2 are replaced by PyTorch and torchvision. The preprocessing is reimplemented from Pylearn2.
- SVHN local contrast normalization is applied to all channels. Pylearn2's version only normalized one channel.
- Validation and test errors are computed on all the examples, including the last incomplete batch.

## License

GPL v3, as the original code (see `LICENSE.txt`).
