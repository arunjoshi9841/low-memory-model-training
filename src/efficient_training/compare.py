import argparse
from pathlib import Path

import torch

from .models import MODEL_NAMES, load_model


def compare(reference: torch.nn.Module, candidate: torch.nn.Module, width: int) -> tuple[float, float]:
    x = torch.randn(32, width)
    with torch.no_grad():
        difference = (reference(x) - candidate(x)).abs()
    return float(difference.max()), float(difference.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare compressed model outputs")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("models", nargs="+", choices=MODEL_NAMES[1:])
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=6)
    args = parser.parse_args()

    reference = load_model("full", args.checkpoint, args.width, args.depth)
    for name in args.models:
        candidate = load_model(name, args.checkpoint, args.width, args.depth)
        maximum, mean = compare(reference, candidate, args.width)
        print(f"{name}: max={maximum:.6f}, mean={mean:.6f}")


if __name__ == "__main__":
    main()
