import torch

from .architecture import ResidualNetwork
from .quantization import Linear4Bit


class QLoRALinear(Linear4Bit):
    """Frozen 4-bit weights with a trainable low-rank update."""

    def __init__(
        self, in_features: int, out_features: int, rank: int = 32, group_size: int = 16
    ) -> None:
        super().__init__(in_features, out_features, group_size=group_size)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.lora_a = torch.nn.Linear(in_features, rank, bias=False)
        self.lora_b = torch.nn.Linear(rank, out_features, bias=False)
        torch.nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + self.lora_b(self.lora_a(x))


class QLoRANetwork(ResidualNetwork):
    def __init__(
        self, width: int = 1024, depth: int = 6, rank: int = 32, group_size: int = 16
    ) -> None:
        factory = lambda inputs, outputs: QLoRALinear(inputs, outputs, rank, group_size)
        super().__init__(width, depth, linear=factory)
        self.requires_grad_(False)
        for module in self.modules():
            if isinstance(module, QLoRALinear):
                module.lora_a.requires_grad_(True)
                module.lora_b.requires_grad_(True)
