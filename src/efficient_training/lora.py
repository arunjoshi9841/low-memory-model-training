import torch

from .architecture import ResidualNetwork
from .half_precision import HalfLinear


class LoRALinear(HalfLinear):
    """Frozen FP16 linear layer with a trainable low-rank update."""

    def __init__(self, in_features: int, out_features: int, rank: int = 32) -> None:
        super().__init__(in_features, out_features)
        self.lora_a = torch.nn.Linear(in_features, rank, bias=False)
        self.lora_b = torch.nn.Linear(rank, out_features, bias=False)
        torch.nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + self.lora_b(self.lora_a(x))


class LoRANetwork(ResidualNetwork):
    def __init__(self, width: int = 1024, depth: int = 6, rank: int = 32) -> None:
        factory = lambda inputs, outputs: LoRALinear(inputs, outputs, rank)
        super().__init__(width, depth, linear=factory)
        self.requires_grad_(False)
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.lora_a.requires_grad_(True)
                module.lora_b.requires_grad_(True)
