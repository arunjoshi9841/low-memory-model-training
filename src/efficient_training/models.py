from pathlib import Path

import torch

from .architecture import FullPrecisionNetwork
from .half_precision import HalfLinear, HalfPrecisionNetwork
from .lora import LoRALinear, LoRANetwork
from .qlora import QLoRALinear, QLoRANetwork
from .quantization import Linear4Bit, QuantizedNetwork

MODEL_NAMES = ("full", "half", "int4", "lora", "qlora")


def build_model(
    name: str, width: int = 1024, depth: int = 6, rank: int = 32, group_size: int = 16
) -> torch.nn.Module:
    if name == "full":
        return FullPrecisionNetwork(width, depth)
    if name == "half":
        return HalfPrecisionNetwork(width, depth)
    if name == "int4":
        return QuantizedNetwork(width, depth, group_size)
    if name == "lora":
        return LoRANetwork(width, depth, rank)
    if name == "qlora":
        return QLoRANetwork(width, depth, rank, group_size)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_NAMES)}")


@torch.no_grad()
def copy_reference_weights(reference: FullPrecisionNetwork, target: torch.nn.Module) -> None:
    source_linears = [module for module in reference.modules() if isinstance(module, torch.nn.Linear)]
    # LoRA adapter layers are ordinary Linear modules, so select only the base layers by type.
    target_linears = [
        module for module in target.modules() if isinstance(module, (HalfLinear, Linear4Bit))
    ]
    if len(source_linears) != len(target_linears):
        raise ValueError("Source and target architectures do not match")

    for source, destination in zip(source_linears, target_linears):
        if isinstance(destination, Linear4Bit):
            destination.set_weight(source.weight, source.bias)
        else:
            destination.weight.copy_(source.weight.to(destination.weight.dtype))
            if destination.bias is not None and source.bias is not None:
                destination.bias.copy_(source.bias.to(destination.bias.dtype))

    source_state = reference.state_dict()
    target_state = target.state_dict()
    for name, value in source_state.items():
        if "layers" not in name and name in target_state and target_state[name].shape == value.shape:
            target_state[name].copy_(value.to(target_state[name].dtype))


def load_model(
    name: str,
    checkpoint: str | Path,
    width: int = 1024,
    depth: int = 6,
    rank: int = 32,
    group_size: int = 16,
) -> torch.nn.Module:
    reference = FullPrecisionNetwork(width, depth)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reference.load_state_dict(state)
    if name == "full":
        return reference
    target = build_model(name, width, depth, rank, group_size)
    copy_reference_weights(reference, target)
    return target
