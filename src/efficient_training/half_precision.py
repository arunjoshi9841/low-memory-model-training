import torch

from .architecture import ResidualNetwork


class HalfLinear(torch.nn.Linear):
    """Frozen FP16 weights with outputs returned in the input dtype."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias)
        self.requires_grad_(False)
        self.to(torch.float16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x.to(torch.float16), self.weight, self.bias).to(x.dtype)


class HalfPrecisionNetwork(ResidualNetwork):
    def __init__(self, width: int = 1024, depth: int = 6) -> None:
        super().__init__(width, depth, linear=HalfLinear)
        self.requires_grad_(False)
