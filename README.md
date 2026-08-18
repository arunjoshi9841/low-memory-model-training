# Low-Memory Model Training

This project compares a residual neural network in full precision, half precision, 4-bit weight-only quantization, LoRA, and QLoRA. The code focuses on how storage and trainable parameter counts change across the different versions.

## Contents

- `architecture.py`: shared residual network structure
- `half_precision.py`: frozen FP16 linear layers
- `quantization.py`: blockwise 4-bit packing and dequantization
- `lora.py`: low-rank adapters over FP16 weights
- `qlora.py`: low-rank adapters over 4-bit weights
- `models.py`: model construction and checkpoint loading
- `stats.py`: parameter and storage comparison
- `compare.py`: numerical output comparison

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

## Usage

Print model sizes without loading a checkpoint:

```bash
python -m efficient_training.stats full half int4 lora qlora
```

Compare compressed models against a full-precision checkpoint:

```bash
python -m efficient_training.compare path/to/model.pth half int4 lora qlora
```

The checkpoint should contain a state dictionary from `FullPrecisionNetwork`. Model weights are not included in this repository.

## Results

The statistics command reports logical parameters, trainable parameters, and parameter storage. Numerical differences depend on the checkpoint and quantization group size, so no benchmark values are included here.

## Limitations

The network is a compact test bed rather than a production language model. The 4-bit layers dequantize weights during each forward pass, which keeps the implementation readable but does not provide the speed of a fused quantization kernel.

This project began as academic work; this repository contains only the implementation.
