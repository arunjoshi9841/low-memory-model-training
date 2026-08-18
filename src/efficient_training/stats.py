import argparse
from dataclasses import dataclass

import torch

from .models import MODEL_NAMES, build_model
from .quantization import Linear4Bit


@dataclass(frozen=True)
class ModelStats:
    logical_parameters: int
    trainable_parameters: int
    parameter_bytes: int


def collect_stats(model: torch.nn.Module) -> ModelStats:
    tensors = list(model.parameters()) + list(model.buffers())
    quantized_weights = sum(
        module.in_features * module.out_features
        for module in model.modules()
        if isinstance(module, Linear4Bit)
    )
    return ModelStats(
        logical_parameters=sum(parameter.numel() for parameter in model.parameters()) + quantized_weights,
        trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        parameter_bytes=sum(tensor.numel() * tensor.element_size() for tensor in tensors),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare model parameter storage")
    parser.add_argument("models", nargs="*", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=6)
    args = parser.parse_args()

    print(f"{'model':<8} {'parameters':>14} {'trainable':>14} {'storage (MiB)':>15}")
    for name in args.models:
        stats = collect_stats(build_model(name, args.width, args.depth))
        print(
            f"{name:<8} {stats.logical_parameters:>14,} {stats.trainable_parameters:>14,} "
            f"{stats.parameter_bytes / 2**20:>15.2f}"
        )


if __name__ == "__main__":
    main()
