import argparse
import torch
import deploy
from datasets import load_dataset
from models import build_model
from train import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--numpy", action="store_true",
                        help="float inference with the folded binary weights")
    parser.add_argument("--fixed-point", action="store_true",
                        help="fixed point inference with the folded binary weights")
    parser.add_argument("--nob", type=int, default=12, help="fixed point: total number of bits, sign included")
    parser.add_argument("--noib", type=int, default=6, help="fixed point: number of integer bits")
    parser.add_argument("--export", metavar="PATH", help="save the folded parameters to a .npz file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    name, cfg = checkpoint["dataset"], checkpoint["config"]
    print(f"{args.checkpoint}: {name}, epoch {checkpoint['epoch']}, "
          f"binary={cfg['binary']}, stochastic={cfg['stochastic']}")

    model = build_model(name, cfg).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    data = load_dataset(name, args.data_dir, device, cfg)

    for split in ("val", "test"):
        err, loss = evaluate(model, data[split], cfg["batch_size"], data["transform"])
        print(f"PyTorch {split:4s} error rate: {err:.2f}%   loss: {loss:.5f}")

    if not (args.numpy or args.fixed_point or args.export):
        return

    if name != "mnist":
        parser.error("--numpy, --fixed-point and --export are only supported for the MNIST MLP")
    if cfg["stochastic"]:
        print("Warning: with stochastic BinaryConnect the PyTorch model uses the real-valued "
              "weights at test time, so the binary-weight results below will differ.")

    parameters = deploy.fold_mlp(model)
    if args.export:
        deploy.save_parameters(args.export, parameters)
        print("Folded parameters saved to " + args.export)

    X_test, y_test = data["test"]
    x = X_test.reshape(len(X_test), -1).cpu().numpy()
    t = y_test.cpu().numpy()

    if args.numpy:
        err = deploy.error_rate(deploy.forward(parameters, x), t)
        print(f"numpy binary weights test error rate: {err:.2f}%")
    if args.fixed_point:
        err = deploy.error_rate(deploy.forward_fixed_point(parameters, x, args.nob, args.noib), t)
        print(f"numpy fixed point ({args.nob} bits, {args.noib} integer) test error rate: {err:.2f}%")


if __name__ == "__main__":
    main()
