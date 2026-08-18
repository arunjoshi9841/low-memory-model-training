from collections.abc import Callable

import torch

LinearFactory = Callable[[int, int], torch.nn.Module]


class FeatureNorm(torch.nn.Module):
    """Layer normalization over the final feature dimension."""

    def __init__(self, width: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.width = width
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(width))
        self.bias = torch.nn.Parameter(torch.zeros(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.layer_norm(x, (self.width,), self.weight, self.bias, self.eps)


class ResidualBlock(torch.nn.Module):
    def __init__(self, width: int, linear: LinearFactory) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            linear(width, width),
            torch.nn.ReLU(),
            linear(width, width),
            torch.nn.ReLU(),
            linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x) + x


class ResidualNetwork(torch.nn.Module):
    def __init__(self, width: int = 1024, depth: int = 6, linear: LinearFactory | None = None) -> None:
        super().__init__()
        self.width = width
        self.depth = depth
        make_linear = linear or (lambda inputs, outputs: torch.nn.Linear(inputs, outputs))

        layers: list[torch.nn.Module] = []
        for index in range(depth):
            layers.append(ResidualBlock(width, make_linear))
            if index < depth - 1:
                layers.append(FeatureNorm(width))
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class FullPrecisionNetwork(ResidualNetwork):
    """Reference network with standard FP32 linear layers."""
