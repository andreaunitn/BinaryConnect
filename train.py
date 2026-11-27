import argparse
import os
import time

import numpy as np
import torch

import binary_connect
from config import CONFIGS
from datasets import hinge_targets, load_dataset
from models import build_model


def squared_hinge_loss(output, target):
    return torch.mean(torch.clamp(1. - target * output, min=0.) ** 2)


def batches(X, labels, batch_size, transform=None, shuffle=False, drop_last=False):
    """Yields (x, labels) mini-batches from tensors that are already on the device."""
    n = len(X)
    order = torch.randperm(n, device=X.device) if shuffle else None
    stop = n - n % batch_size if drop_last else n
    for i in range(0, stop, batch_size):
        idx = order[i:i + batch_size] if shuffle else slice(i, i + batch_size)
        x = X[idx]
        yield (transform(x) if transform else x), labels[idx]


def train_epoch(model, optimizer, data, batch_size, transform):
    """Trains the model a full epoch (on the whole dataset). Returns the mean loss."""
    model.train()
    total, count = 0., 0
    for x, labels in batches(*data, batch_size, transform, shuffle=True, drop_last=True):
        optimizer.zero_grad(set_to_none=True)
        loss = squared_hinge_loss(model(x), hinge_targets(labels))
        loss.backward()
        optimizer.step()
        binary_connect.clip_weights(model)
        total += loss.detach()
        count += 1
    return (total / count).item()


@torch.no_grad()
def evaluate(model, data, batch_size, transform):
    """Returns (error rate in %, mean loss) on a whole dataset, at test-time behaviour."""
    model.eval()
    loss, errors = 0., 0
    for x, labels in batches(*data, batch_size, transform):
        output = model(x)
        loss += squared_hinge_loss(output, hinge_targets(labels)) * len(x)
        errors += (output.argmax(dim=1) != labels).sum()
    n = len(data[0])
    return (errors / n * 100).item(), (loss / n).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=sorted(CONFIGS))
    parser.add_argument("--num-epochs", type=int, help="override the number of epochs")
    parser.add_argument("--binary", action=argparse.BooleanOptionalAction, default=None,
                        help="override BinaryConnect on/off")
    parser.add_argument("--stochastic", action=argparse.BooleanOptionalAction, default=None,
                        help="override stochastic/deterministic binarization")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", help="checkpoint path (default: checkpoints/<dataset>.pt)")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    # for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = dict(CONFIGS[args.dataset])
    for key in ("num_epochs", "binary", "stochastic"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    # Decaying LR
    cfg["LR_decay"] = (cfg["LR_fin"] / cfg["LR_start"]) ** (1. / cfg["num_epochs"])

    print("dataset = " + args.dataset)
    print("device = " + str(device))
    for key, value in cfg.items():
        print(f"{key} = {value}")

    output = args.output or os.path.join("checkpoints", args.dataset + ".pt")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)

    print("Loading the " + args.dataset + " dataset...")
    data = load_dataset(args.dataset, args.data_dir, device, cfg)
    transform = data["transform"]
    for split in ("train", "val", "test"):
        print(f"  {split}: {len(data[split][0])} examples")

    print("Building the model...")
    model = build_model(args.dataset, cfg).to(device)
    print(model)

    # binary weights: LR * W_LR_scale, clipped to [-H, H] after each update;
    # other parameters: LR
    optimizer = binary_connect.make_optimizer(model, cfg["LR_start"])

    print("Training...")
    batch_size = cfg["batch_size"]
    best_val_err, best_epoch = 100., 1
    test_err = test_loss = float("nan")
    LR = cfg["LR_start"]

    for epoch in range(cfg["num_epochs"]):
        start_time = time.time()

        binary_connect.set_learning_rate(optimizer, LR)
        train_loss = train_epoch(model, optimizer, data["train"], batch_size, transform)
        val_err, val_loss = evaluate(model, data["val"], batch_size, transform)

        # test if validation error went down
        if val_err <= best_val_err:
            best_val_err, best_epoch = val_err, epoch + 1
            test_err, test_loss = evaluate(model, data["test"], batch_size, transform)
            torch.save({"dataset": args.dataset, "config": cfg, "epoch": epoch + 1,
                        "val_err": val_err, "test_err": test_err,
                        "state_dict": model.state_dict()}, output)

        epoch_duration = time.time() - start_time

        print(f"Epoch {epoch + 1} of {cfg['num_epochs']} took {epoch_duration:.1f}s")
        print(f"  LR:                            {LR}")
        print(f"  training loss:                 {train_loss}")
        print(f"  validation loss:               {val_loss}")
        print(f"  validation error rate:         {val_err}%")
        print(f"  best epoch:                    {best_epoch}")
        print(f"  best validation error rate:    {best_val_err}%")
        print(f"  test loss:                     {test_loss}")
        print(f"  test error rate:               {test_err}%")

        # decay the LR
        LR *= cfg["LR_decay"]

    print("Best model saved to " + output)


if __name__ == "__main__":
    main()
