import torch

from .architecture import ResidualNetwork


def block_quantize_4bit(x: torch.Tensor, group_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a flat tensor into unsigned 4-bit values with one scale per group."""
    if x.ndim != 1:
        raise ValueError("Input must be one-dimensional")
    if group_size <= 0 or group_size % 2:
        raise ValueError("group_size must be a positive even number")
    if x.numel() % group_size:
        raise ValueError("Input length must be divisible by group_size")

    groups = x.reshape(-1, group_size).to(torch.float32)
    scales = groups.abs().amax(dim=1, keepdim=True)
    safe_scales = scales.clamp_min(torch.finfo(torch.float32).eps)
    levels = ((groups / safe_scales + 1.0) * 7.5).round().clamp(0, 15).to(torch.uint8)
    packed = levels[:, 0::2] | (levels[:, 1::2] << 4)
    return packed, scales.to(torch.float16)


def block_dequantize_4bit(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Restore a flat FP32 tensor from packed values and per-group scales."""
    if packed.ndim != 2 or scales.ndim != 2 or scales.shape[1] != 1:
        raise ValueError("Unexpected packed tensor or scale shape")
    if packed.shape[0] != scales.shape[0]:
        raise ValueError("Packed values and scales must have the same group count")

    levels = torch.empty(
        packed.shape[0], packed.shape[1] * 2, dtype=torch.uint8, device=packed.device
    )
    levels[:, 0::2] = packed & 0x0F
    levels[:, 1::2] = (packed >> 4) & 0x0F
    return (((levels.to(torch.float32) / 7.5) - 1.0) * scales.to(torch.float32)).reshape(-1)


class Linear4Bit(torch.nn.Module):
    """Weight-only 4-bit linear layer with FP32 computation."""

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, group_size: int = 16
    ) -> None:
        super().__init__()
        if (in_features * out_features) % group_size:
            raise ValueError("Layer size must be divisible by group_size")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        groups = in_features * out_features // group_size
        self.register_buffer("packed_weight", torch.zeros(groups, group_size // 2, dtype=torch.uint8))
        self.register_buffer("weight_scales", torch.zeros(groups, 1, dtype=torch.float16))
        self.bias = torch.nn.Parameter(torch.zeros(out_features)) if bias else None

    @torch.no_grad()
    def set_weight(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        packed, scales = block_quantize_4bit(weight.detach().reshape(-1), self.group_size)
        self.packed_weight.copy_(packed)
        self.weight_scales.copy_(scales)
        if self.bias is not None and bias is not None:
            self.bias.copy_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = block_dequantize_4bit(self.packed_weight, self.weight_scales)
        weight = weight.reshape(self.out_features, self.in_features).to(x.dtype)
        return torch.nn.functional.linear(x, weight, self.bias)


class QuantizedNetwork(ResidualNetwork):
    def __init__(self, width: int = 1024, depth: int = 6, group_size: int = 16) -> None:
        factory = lambda inputs, outputs: Linear4Bit(inputs, outputs, group_size=group_size)
        super().__init__(width, depth, linear=factory)
        self.requires_grad_(False)
