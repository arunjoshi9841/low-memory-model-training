import unittest

import torch

from efficient_training.architecture import FullPrecisionNetwork
from efficient_training.models import build_model, copy_reference_weights
from efficient_training.quantization import block_dequantize_4bit, block_quantize_4bit


class QuantizationTests(unittest.TestCase):
    def test_round_trip_is_finite(self) -> None:
        values = torch.linspace(-1, 1, 32)
        packed, scales = block_quantize_4bit(values, group_size=16)
        restored = block_dequantize_4bit(packed, scales)
        self.assertTrue(torch.isfinite(restored).all())
        self.assertLess(float((values - restored).abs().max()), 0.15)

    def test_zero_block(self) -> None:
        values = torch.zeros(32)
        packed, scales = block_quantize_4bit(values, group_size=16)
        restored = block_dequantize_4bit(packed, scales)
        self.assertTrue(torch.equal(restored, values))


class ModelTests(unittest.TestCase):
    def test_variants_preserve_shape(self) -> None:
        reference = FullPrecisionNetwork(width=16, depth=2)
        x = torch.randn(3, 16)
        for name in ("half", "int4", "lora", "qlora"):
            model = build_model(name, width=16, depth=2, rank=4, group_size=8)
            copy_reference_weights(reference, model)
            self.assertEqual(model(x).shape, x.shape)

    def test_adapters_limit_trainable_parameters(self) -> None:
        full = build_model("full", width=16, depth=2)
        lora = build_model("lora", width=16, depth=2, rank=4)
        full_trainable = sum(p.numel() for p in full.parameters() if p.requires_grad)
        lora_trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
        self.assertLess(lora_trainable, full_trainable)
        self.assertTrue(
            all("lora_" in name for name, parameter in lora.named_parameters() if parameter.requires_grad)
        )


if __name__ == "__main__":
    unittest.main()
