"""Memory-efficient neural network variants."""

from .architecture import FullPrecisionNetwork
from .models import build_model, load_model

__all__ = ["FullPrecisionNetwork", "build_model", "load_model"]
