# ASQuant: Adaptive Quantization Range Learning

**ASQuant** is a PyTorch post-training quantization (PTQ) framework for W4A4 (4-bit weights and 4-bit activations), requiring only 1024 calibration images. It is an adaptive quantization range learning scheme based upon joint clipping-power transform that reshapes weight and activation distributions to improve PTQ performance.  Its performance is validated on ResNet-18, 34, 50, 101, and 152, lightweight architectures, and CIFAR-100. ASQuant incurs negligible top-1 accuracy degradation under 8-bit and 6-bit quantization, whereas the accuracy drop for ResNet models at 4-bit is approximately 1% or lower.

## Results

All ImageNet results use the **torchvision IMAGENET1K_V1 pretrained weights** as the
common FP32 baseline; calibration = 1024 training images; seed = 42, fully
deterministic (run-to-run noise band ±0.02). First conv / last fc are kept at 8-bit.

### ResNet family (ImageNet-1K val, Top-1)

| Model | FP32 | **ASQuant** | AdaQuant | BitSplit | LAPQ | ACIQ-Mix | QDrop | BRECQ | PD-Quant |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-18 | 69.76 | **68.82** | 65.94 | 67.40 | 60.06 | 64.56 | 68.06 | 68.51 | 68.06 |
| ResNet-34 | 73.30 | **72.30** | 70.70 | 71.38 | 65.92 | 69.88 | 71.60 | 71.72 | 71.69 |
| ResNet-50 | 76.16 | **75.10** | 72.54 | 73.63 | 70.91 | 71.74 | 74.66 | 74.83 | 74.80 |
| ResNet-101 | 77.38 | **76.44** | 73.62 | 73.78 | 62.21 | 75.02 | 75.61 | 72.60 | 75.92 |
| ResNet-152 | 78.31 | **77.42** | 74.75 | 75.70 | 59.23 | 75.92 | 76.44 | 72.48 | 76.54 |

ASQuant is **best on all five rows** (mean 73.17 on r18–r101; +0.90 over the strongest baseline on r152).

### Lightweight networks (ImageNet-1K val, Top-1)

| Model | FP32 | **ASQuant** | AdaQuant | LAPQ | BRECQ | QDrop | PD-Quant |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 71.88 | 58.66 | 12.56 | 47.85 | 40.11 | 21.98 | **60.59** |
| RegNetX-800MF | 75.21 | **73.08** | — | 55.89 | 72.13 | 72.63 | 72.84 |
| RegNetX-3.2GF | 78.36 | **76.95** | — | 65.03 | 71.28 | 76.19 | 76.30 |
| MnasNet-1.0 | 73.46 | 58.90 | — | 42.44 | 47.90 | **65.83** | 65.44 |

ASQuant is best on both RegNetX rows under the same torchvision baseline.
Note: several baselines are highly sensitive to the checkpoint (e.g. QDrop MobileNetV2
scores 67.9 on the authors' private checkpoint vs 21.98 on torchvision weights);
all numbers above are measured on the identical torchvision V1 weights.

### CIFAR-100 (ResNet-20, shared self-trained checkpoint, FP32 = 68.53)

| ASQuant | PD-Quant | QDrop | BRECQ |
|---|---|---|---|
| **66.97** | 66.83 | 66.55 | 66.47 |

## Method overview

Quantization configuration (final, v10):

- **Main-path convolutions**: 4-bit weights (per-channel symmetric, power-mapped
  grid with exponent β_w, GSS + blockwise Adam, annealed AdaRound rounding) +
  4-bit activations (per-channel α_z + per-channel z_max for layers with
  channels ≤ MAXC, activation power mapping β_z).
- **Final structural components** (each validated by controlled ablations):
  - `DS_MAIN + PASS2` — downsample/projection 4-bit absorbed into blockwise
    reconstruction as a two-stage procedure;
  - `L1IN8` — 8-bit input activation for the first conv of the first block;
  - `zp-asym` — zero-point asymmetric quantization of the stem conv input;
  - **β_w = 0.5 frozen** weight power mapping (lightweight dw nets use β_w = 1.0:
    per-arch split); **α_w ≡ 1** (MinMax, no weight clipping);
  - **β_z = 0.5** activation power mapping (per-arch / per-dataset: MnasNet 0.75,
    CIFAR-100 0.75; ImageNet default remains 0.5);
  - signed-input handling for depthwise/separable nets: SignedSym detection +
    hybrid affine/symmetric assignment, deep per-channel symmetric z_max (dpc),
    DFQ-style bias correction (MnasNet), per-arch MAXC.
- **Sensitive layers at 8-bit**: stem conv (AdaRound weights) and classifier.

## Repository layout

| File | Purpose |
|---|---|
| `asquant.py` | Final pipeline for ImageNet ResNet-18/34/50/101/152. Zero env vars = final recipe. |
| `asquant_light.py` | Final pipeline for lightweight nets: `mobilenet_v2`, `regnet_x_800mf`, `regnet_x_3_2gf`, `mnasnet1_0`, and `resnet20_cifar100`. Per-architecture defaults are baked in; zero env vars = championship recipe. |

## Requirements

- Python ≥ 3.10, PyTorch ≥ 2.x + torchvision (developed and verified on
  torch 2.6.0 + cu124)
- One CUDA GPU (a single 48 GB card was used; reduce `ASQ_STEP4_CHUNK` if OOM)
- ImageNet-1K (ILSVRC2012) for ImageNet runs; CIFAR-100 (python version) +
  a ResNet-20 FP32 checkpoint for CIFAR runs

## Quick start

### ResNet (ImageNet)

```bash
# Final recipe out of the box; models: resnet18/34/50/101/152
ASQ_MODEL=resnet18 ASQ_DATA=/path/to/imagenet python -u asquant.py
```

Reference runtime on a single 48 GB GPU: r18 ≈ 7 min, r34 ≈ 10 min,
r50 ≈ 27 min, r101 ≈ 40 min, r152 ≈ 55 min.

### Lightweight networks (ImageNet)

```bash
# models: mobilenet_v2 / regnet_x_800mf / regnet_x_3_2gf / mnasnet1_0
ASQ_MODEL=mobilenet_v2 ASQ_DATA=/path/to/imagenet python -u asquant_light.py
```

### CIFAR-100 (ResNet-20)

```bash
ASQ_MODEL=resnet20_cifar100 ASQ_DATA=/path/to/cifar100 \
ASQ_CKPT=/path/to/resnet20_cifar100_fp32.pth \
python -u asquant_light.py
```

Expected outputs (deterministic, seed = 42):

| Model | Expected Top-1 |
|---|---|
| resnet18 / 34 / 50 / 101 / 152 | 68.82 / 72.30 / 75.10 / 76.44 / 77.42 |
| mobilenet_v2 / mnasnet1_0 | 58.66 / 58.90 |
| regnet_x_800mf / regnet_x_3_2gf | 73.08 / 76.95 |
| resnet20_cifar100 | 66.97 |

Run-to-run deviation should stay within the ±0.02 noise band.

## Key environment variables (all optional; defaults = final recipe)

| Env | Default | Meaning |
|---|---|---|
| `ASQ_MODEL` | `resnet18` / `mobilenet_v2` | Architecture to quantize |
| `ASQ_DATA` | `./imagenet` | Dataset root (ImageNet, or CIFAR-100 dir) |
| `ASQ_CKPT` | — | (CIFAR only) FP32 ResNet-20 checkpoint path |
| `ASQ_CALIB` | `1024` | Number of calibration samples |
| `ASQ_BETA_Z` | `0.5` | Activation power-mapping exponent (1.0 = linear) |
| `ASQ_W_BETA` | `0.5` | Weight power-mapping exponent |
| `ASQ_W_BETA_FREEZE` | `1` | Freeze β_w (0 = Adam refinement, v9 behavior) |
| `ASQ_FIX_AW` | `1` | α_w ≡ 1 MinMax weight range (skip weight GSS) |
| `ASQ_FIX_AZ` | `0` | α_z ≡ 1 MinMax activation range |
| `ASQ_STEP4_CHUNK` | `256` | Intra-batch chunking in Step 4 / GSS (math-equivalent, anti-OOM) |
| `ASQ_SIGNED_AFFINE` | per-arch | Signed-input activation handling (light nets) |
| `ASQ_BIAS_CORR` | per-arch | DFQ-style bias correction (MnasNet) |
| `ASQ_ACT_PMAX_MAXC` | per-arch | Channel threshold for per-channel z_max / hybrid split |

The retained knobs (β_w, β_w-freeze, fix-α_w, fix-α_z, β_z, DS_MAIN/PASS2, and the
per-arch lightweight options) are documented in the in-file docstrings; defaults
always reproduce the published numbers.

## Citation

If you find this code useful, please cite:

```bibtex
@misc{asquant2026,
  title  = {ASQuant: Adaptive Quantization Range Learning},
  author = {Yujia Wang},
  year   = {2026},
  url    = {https://github.com/yujiawangpsu/ASQuant}
}
```

## License

This project is released under the [MIT License](LICENSE).

