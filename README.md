# 🧬 MorphoDet v1.0 — Ultra-Tiny Sparse Morphogenetic & Evolutionary Object Detection

[![Version: 1.0.0](https://img.shields.io/badge/version-1.0.0-brightgreen.svg)](#measured-model-profiles-morphodet-v10-coco-80-classes)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](#installation)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paradigm: Evo-Devo ALife](https://img.shields.io/badge/Paradigm-Evo--Devo%20ALife-8a2be2.svg)](#core-novelty)

> **Rethinking Edge Computer Vision beyond static feed-forward CNNs and Vision Transformers.**  
> **MorphoDet v1.0** replaces multi-stage Backbone–FPN–Head–NMS pipelines with a **single weight-shared Morphogenetic Cell DNA + Endocrine Global Signaling**, **Diversity-Aware Apoptosis Top-K sparsity**, **1→4 biological Mitosis**, **CTM Temporal Neural Synchronization + D-FINE FDR + Differentiable WTA Lateral Inhibition Hunter Agents**, and a **Zero-Cost + BOP-Elites Surrogate MAP-Elites** evolutionary outer loop.  
> 📐 Full mathematical formulations & BibTeX paper citations: [docs/THEORY_AND_ROADMAP.md](docs/THEORY_AND_ROADMAP.md).

---

## ✨ Core Novelty

Current edge detectors (YOLO, RT-DETR, D-FINE, MobileNet) hit diminishing returns from **static per-layer weight bloat** and **dense background compute**. Conversely, naive Neural Cellular Automata (NCA) achieve ultra-low parameters but high latency due to 30–60 full-image steps.

**MorphoDet v1.0 achieves BOTH `< 100K–230K params (< 0.22 MB INT8)` AND `~0.14–1.22 GFLOPs`** through five biologically inspired, paper-backed mechanisms:

1. **Unified Weight-Shared `MorphoCell` DNA + Endocrine Global Signaling (Stages 1 & 3):**  
   A single compact cellular rule drives both coarse peripheral processing and sparse high-resolution refinement via **Temporal Gene Expression (Step FiLM)** and **Endocrine Global Broadcast** (full-image receptive field from Step 1). Its weights stay resident in edge SRAM/L2 cache, regularized by a **DEQDet Equilibrium Contraction Loss** enabling **Adaptive Test-Time Compute** (`extra_fine_steps`).
2. **Diversity-Aware Apoptosis Gate + 1→4 Mitosis (Stage 2):**  
   Scores macro-tiles by `Vitality - β·Redundancy` (*D2Pruner / SMART Pruning*) so large foreground objects never starve distant small objects (`AP_small`), prunes 75–80% of background with **static Top-K shapes** (100% NPU/TensorRT/ONNX friendly) + **Straight-Through Estimator (STE)**, divides surviving `2×2` tiles into `4×4` stride-8 patches, and injects crisp details from the dormant Retina Cache.
3. **Competitive Hunter Agents: CTM Synchronization + D-FINE FDR + WTA Lateral Inhibition (Stage 4):**  
   Spawns `N` spatially diverse agents via `3×3` **Local-Peak Repulsion**, accumulates cross-step **CTM Temporal Neural Synchronization** (*Sakana AI, arXiv:2505.05522*), refines discrete 8-bin **D-FINE FDR** box distributions (*ICLR 2025, arXiv:2410.13842*), and suppresses duplicate detections natively via 3-scalar **Differentiable Class-Aware WTA Lateral Inhibition** (NMS-free).
4. **Zero-Inference-Cost SOTA Training Boosters:**  
   Combines **DEIM Matchability-Aware Loss (MAL)**, **D-FINE GO-LSD Self-Distillation**, **Contrastive Denoising (CDN)**, **Training-Only Dense O2M Auxiliary Head**, **Model EMA**, **DEIM 3-Stage Augmentation Schedule**, and optional **Frozen Pretrained Foundation Teacher Distillation** (DINOv2 / ConvNeXt / D-FINE) — adding **0 parameters and 0 FLOPs at deployment**.
5. **Zero-Cost + BOP-Elites Surrogate MAP-Elites Evolution (Outer Loop):**  
   Pre-screens mutated DNA embryos in `< 0.3s` with training-free **SynFlow + Feature Expressivity** and ranks candidates via an **RBF Gaussian Process UCB Surrogate** (*BOP-Elites, arXiv:2307.09326*) to illuminate the entire `(Params × Latency × mAP)` Pareto frontier.

---

## 🏗️ Architecture Overview

```text
                      INPUT IMAGE [3 x 640 x 640]
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
       ┌─────────────────────────┐   ┌─────────────────────────┐
       │  RETINA STEM (Ngoại vi) │   │ RETINA CACHE (Chi tiết) │
       │  Stride-16 (~7K params) │   │ Stride-8  (~5K params)  │
       │  Out: [96 x 40 x 40]    │   │ Out: [32 x 80 x 80]     │
       └────────────┬────────────┘   │ (Dormant until Mitosis) │
                    │                └────────────┬────────────┘
                    ▼                             │
       ╔═════════════════════════╗                │
       ║  SHARED MORPHOCELL DNA  ║◄───┐ (T_c = 2) │
       ║  Perception + Endocrine ║────┘           │
       ║  + SwiGLU + Step FiLM   ║                │
       ╚════════════┬════════════╝                │
                    │                             │
                    ▼                             │
       ┌─────────────────────────┐                │
       │ DIVERSITY APOPTOSIS GATE│                │
       │ Vitality - β·Redundancy │                │
       │ ──► Prune 80% bg (STE)  │                │
       │ ──► Static Top-K=80     │                │
       └────────────┬────────────┘                │
                    │                             │
                    ▼                             │
       ┌─────────────────────────┐                │
       │   MITOSIS (1 -> 4)      │◄───────────────┘
       │ 80 tiles -> [80,C,4,4]  │  (Gather crisp stride-8
       │ + Global Hormone Signal │   details ONLY on Top-K!)
       └────────────┬────────────┘
                    │
                    ▼
       ╔═════════════════════════╗
       ║  SHARED MORPHOCELL DNA  ║◄───┐ (T_f = 3 + adaptive)
       ║  (SAME WEIGHTS REUSED)  ║────┘
       ╚════════════┬════════════╝
                    │
                    ▼
       ┌─────────────────────────┐
       │ FOVEATED CANVAS [80x80] │  Peripheral coarse context +
       │  + COMPETITIVE AGENTS   │◄───┐ High-res Top-K fovea
       │  • Local-Peak Repulsion │    │ • Active Foraging (grid_sample)
       │  • CTM Temporal Sync    │────┘ • Lateral Inhibition + WTA
       │  • D-FINE FDR (8 bins)  │      • NMS-free Readout
       └────────────┬────────────┘
                    ▼
       OUTPUT: [B, N, 80] Class Logits + [B, N, 4] Boxes (cx, cy, w, h)
```

---

## 📊 Measured Model Profiles (MorphoDet v1.0, COCO 80 Classes)

Profiled via `python scripts/benchmark.py` (exact runtime FLOPs accounting for weight-shared loops & Top-K sparsity):

| Model | Input | Params | INT8 Size | Exact GFLOPs | CPU Latency / FPS | Breakdown (Retina / SharedCell / Apoptosis / Agents) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`morphodet_nano` v1.0** | `320×320` | **100,110** | **0.095 MB** | **0.136 G** | 19.8 ms (**50.5 FPS**) | `4.4K / 25.4K / 3.4K / 66.9K` |
| **`morphodet_tiny` v1.0** | `640×640` | **227,871** | **0.217 MB** | **1.221 G** | 308.7 ms (CPU) | `7.4K / 70.5K / 6.7K / 143.3K` |
| *YOLOv11n (reference)* | `640×640` | *~2,600,000* | *~2.5 MB* | *~6.5 G* | — | *Static dense CNN + FPN + Head* |

### Empirical Validation Progression (Penn-Fudan Pedestrian, 100% From Scratch, 25 CPU Epochs)

| Version | Key Upgrades | Params (INT8) | Unseen `Recall@50` | Unseen `val_mAP@50` (`conf=0.001, Top-100`) |
| :--- | :--- | :---: | :---: | :---: |
| **v0.2** | Local-Peak Repulsion + CDN + VFL + Look-Forward-Twice | 85,774 (0.082 MB) | 91.7% | 0.2611 (26.1%) |
| **v0.2 + WTA** | + Differentiable Class-Aware WTA Lateral Inhibition *(zero-retrain)* | 85,777 (0.082 MB) | 91.7% | 0.3262 (32.6%, **+6.5%**) |
| **v0.3** | + Endocrine Hormonal Context + Dense O2M Aux + Model EMA | 88,929 (0.085 MB) | **92.9%** | **0.3583 (35.8%, +9.7%)** |
| **v1.0** | + CTM Sync + D-FINE FDR/GO-LSD + DEIM MAL + Diversity Apoptosis + DEQ Eq + BOP-Elites | 97–100K (<0.10 MB) | *Ready for full COCO2017* | *22/22 unit tests passing* |

---

## 📦 Repository Structure

```text
MorphoDet/
├── configs/
│   ├── morphodet_tiny.yaml         # Full COCO2017 640x640 (~228K params, 120 epochs)
│   ├── morphodet_nano.yaml         # Ultra-Tiny Edge 320x320 (~100K params, 120 epochs)
│   └── evolution_map_elites.yaml   # Surrogate + Zero-Cost MAP-Elites config
├── docs/
│   └── THEORY_AND_ROADMAP.md       # Full mathematical derivations & BibTeX citations
├── morphodet/
│   ├── genome.py                   # MorphoGenome DNA, validation, mutation, crossover
│   ├── models/
│   │   ├── retina_stem.py          # Stage 0: Dual-branch Retina Stem
│   │   ├── morpho_cell.py          # Stage 1 & 3: Shared MorphoCell DNA + Endocrine + FiLM
│   │   ├── apoptosis.py            # Stage 2: Diversity-Aware Top-K Apoptosis (STE) + Mitosis
│   │   ├── agents.py               # Stage 4: CTM Sync + D-FINE FDR + WTA + CDN Hunter Agents
│   │   └── detector.py             # Full MorphoDet v1.0 + Adaptive Test-Time Steps
│   ├── losses/
│   │   ├── box_ops.py              # cxcywh <-> xyxy, IoU, GIoU
│   │   ├── matcher.py              # 1-to-1 Hungarian Bipartite Matcher
│   │   ├── criterion.py            # DEIM MAL + L1 + GIoU + D-FINE GO-LSD + DEQ Eq + CDN
│   │   ├── aux_o2m.py              # Training-Only Dense One-to-Many Auxiliary Head
│   │   └── distillation.py         # Frozen CNN/ViT Teacher Feature & Vitality Distillation
│   ├── evolution/
│   │   ├── archive.py              # 2D MAP-Elites Quality-Diversity Archive & Pareto Frontier
│   │   ├── zero_cost.py            # Training-free SynFlow + Feature Expressivity Proxy
│   │   ├── surrogate.py            # Pure-NumPy RBF Gaussian Process BOP-Elites Surrogate
│   │   ├── evaluator.py            # Fast Life Proxy Evaluator + Real Latency Benchmark
│   │   └── engine.py               # Surrogate & Zero-Cost Accelerated EvolutionaryEngine
│   ├── data/
│   │   ├── augmentations.py        # DEIM 3-Stage Suite: Mosaic4, MixUp, ZoomOut, IoUCrop, HSV, Flip
│   │   ├── coco.py                 # Standard COCO JSON Dataset Loader with Stage Switching
│   │   └── synthetic.py            # Zero-download Synthetic PoC Dataset
│   └── utils/
│       ├── config.py               # YAML loader
│       ├── ema.py                  # Exponential Moving Average (ModelEMA)
│       ├── metrics.py              # Params, INT8 MB, Runtime GFLOPs, Latency & mAP@50
│       └── visualization.py        # Vitality heatmap & Apoptosis survivor plotting
├── scripts/
│   ├── prepare_coco2017.py         # Official MS-COCO 2017 resumable downloader & verifier
│   ├── prepare_coco128.py          # Small COCO128 downloader & JSON converter
│   ├── prepare_pennfudan.py        # Penn-Fudan Pedestrian downloader & JSON converter
│   ├── train.py                    # Production trainer (AMP, Warmup, 3-Stage Aug, EMA, Resume)
│   ├── evolve.py                   # Surrogate + Zero-Cost MAP-Elites evolution CLI
│   ├── benchmark.py                # Edge profiling (Params, INT8, GFLOPs, FPS)
│   └── export_onnx.py              # Static-shape ONNX export for TensorRT / CoreML / NPU
└── tests/                          # Full pytest suite (genome, model, losses, augs, evolution)
```

---

## 🚀 Installation

```bash
git clone <your-repo-url> MorphoDet
cd MorphoDet

# Core dependencies (PyTorch, NumPy, PyYAML, SciPy)
pip install -r requirements.txt

# Recommended for COCO2017 image loading, official pycocotools eval, DINOv3 teachers, ONNX, and tests
pip install Pillow matplotlib pycocotools timm transformers onnx onnxruntime pytest
# Or editable install with extras:
pip install -e ".[vision,export,dev]"
```

---

## 📥 Dataset Preparation

### Option A: Official MS-COCO 2017 (Full Benchmark — 118K Train / 5K Val, 80 Classes)
Supports **resumable download** via `curl` and automatically verifies JPEG counts + JSON annotations:

```bash
# Full COCO2017 (~19 GB total; deletes .zip archives automatically after extraction)
python scripts/prepare_coco2017.py --data-root data/coco2017

# Download val2017 + annotations ONLY (~1 GB, great for fast setup/testing)
python scripts/prepare_coco2017.py --data-root data/coco2017 --val-only

# Verify an existing COCO2017 directory
python scripts/prepare_coco2017.py --data-root data/coco2017 --verify-only
```

### Option B: Small Real-Image Benchmarks (Fast CPU / Single-GPU PoC)
```bash
# Penn-Fudan Pedestrian (170 street images, 1 class: person, ~50 MB)
python scripts/prepare_pennfudan.py

# COCO128 (128 COCO images, 80 classes + 1-class objectness JSONs, ~6.7 MB)
python scripts/prepare_coco128.py
```

---

## 🎨 SOTA Detection Augmentation Pipeline (DEIM / D-FINE 3-Stage Schedule)

Implemented purely in PIL + NumPy (`morphodet/data/augmentations.py`, zero `torchvision` issues), MorphoDet follows the **DEIM 3-stage COCO2017 augmentation schedule**:

| Training Stage | Active Epochs (Default 120e) | Enabled Augmentations | Purpose |
| :--- | :---: | :--- | :--- |
| **1. Warmup** | `1 .. 4` | `HorizontalFlip` + mild `Photometric` | Stabilize Apoptosis Gate & Agent spawning |
| **2. Dense O2O** | `5 .. 108` | **4-Image Mosaic** (`p=0.50`) + **MixUp** (`p=0.20`) + **RandomZoomOut** (`p=0.35`, up to `2.0×`) + **RandomIoUCrop** (`p=0.40`) + **HSV Photometric** (`p=0.80`) + **Flip** (`p=0.50`) | Quadruple positive density for 1-to-1 matching & boost `AP_small` / occlusion robustness |
| **3. Clean Fine-Tune** | `109 .. 120` | `HorizontalFlip` + mild `Photometric` only (**Mosaic/MixUp/ZoomOut/IoUCrop OFF**) | Sharpen D-FINE FDR box boundaries on native COCO scale distribution |

Available presets via `--aug-preset`: `strong` (COCO2017 default) | `medium` | `light` | `none`.

---

## 🏋️ Training Commands (Complete CLI Reference)

### 1. Full MS-COCO 2017 Training on GPU (Recommended — with DINOv3 Distillation!)

**MorphoDet-Tiny (`640×640`, ~228K params / 0.22 MB INT8, 1.22 GFLOPs) + Frozen DINOv3-ViT-S/16 Teacher:**
```bash
python scripts/train.py \
  --config configs/morphodet_tiny.yaml \
  --dataset coco2017 \
  --coco-root data/coco2017 \
  --teacher dinov3_vits16 \
  --teacher-weights /path/to/dinov3_vits16_pretrain.pth \
  --epochs 120 \
  --batch-size 32 \
  --lr 2e-3 \
  --warmup-epochs 4 \
  --close-mosaic-epochs 12 \
  --aug-preset strong \
  --amp --amp-dtype bf16 \
  --num-workers 8 \
  --eval-interval 2 \
  --device cuda \
  --save-dir outputs/coco2017_morphodet_tiny_dinov3
```

**MorphoDet-Nano (`320×320`, ~100K params / 0.095 MB INT8, 0.136 GFLOPs) + DINOv3 / DINOv2 / timm Teacher:**
```bash
python scripts/train.py \
  --config configs/morphodet_nano.yaml \
  --dataset coco2017 \
  --coco-root data/coco2017 \
  --teacher timm:vit_small_patch16_dinov3.lvd1689m \
  --epochs 120 \
  --batch-size 64 \
  --lr 3e-3 \
  --warmup-epochs 4 \
  --close-mosaic-epochs 12 \
  --aug-preset strong \
  --amp --amp-dtype bf16 \
  --num-workers 8 \
  --eval-interval 2 \
  --device cuda \
  --save-dir outputs/coco2017_morphodet_nano_dinov3
```

> **Note:** Remove `--teacher ...` to train 100% from scratch without distillation. All teacher adapters are **training-only** (0 extra params & 0 extra FLOPs at inference/ONNX).

### 2. Resume Interrupted Training
```bash
python scripts/train.py \
  --config configs/morphodet_tiny.yaml \
  --dataset coco2017 \
  --coco-root data/coco2017 \
  --resume outputs/coco2017_morphodet_tiny/last_morphodet.pt \
  --amp --amp-dtype bf16 \
  --device cuda \
  --save-dir outputs/coco2017_morphodet_tiny
```

### 3. Train on Penn-Fudan Pedestrian or Any Custom COCO JSON Dataset
```bash
python scripts/train.py \
  --config configs/morphodet_nano.yaml \
  --dataset coco \
  --train-images data/PennFudanPed/PNGImages \
  --train-ann data/PennFudanPed/annotations/instances_train.json \
  --val-images data/PennFudanPed/PNGImages \
  --val-ann data/PennFudanPed/annotations/instances_val.json \
  --epochs 60 \
  --batch-size 8 \
  --lr 4e-3 \
  --warmup-epochs 3 \
  --close-mosaic-epochs 10 \
  --aug-preset medium \
  --save-dir outputs/pennfudan_nano_v1
```

### 4. Train an Evolved Genome Discovered by MAP-Elites
```bash
python scripts/train.py \
  --genome-json outputs/evolution/best_genome.json \
  --dataset coco2017 \
  --coco-root data/coco2017 \
  --img-size 640 \
  --epochs 120 \
  --batch-size 32 \
  --amp --amp-dtype bf16 \
  --device cuda \
  --save-dir outputs/coco2017_evolved_elite
```

### 5. Zero-Download Synthetic PoC Sanity Run
```bash
python scripts/train.py \
  --config configs/morphodet_nano.yaml \
  --dataset synthetic \
  --epochs 5 \
  --batch-size 8 \
  --distill
```

---

## 🧬 Surrogate + Zero-Cost MAP-Elites Evolution

Discover the Pareto frontier `(Params × Edge Latency × Accuracy)` automatically on COCO2017 or Penn-Fudan:

```bash
# Evolve on real Penn-Fudan or COCO2017 (with Zero-Cost SynFlow + BOP-Elites GP Surrogate)
python scripts/evolve.py \
  --config configs/evolution_map_elites.yaml \
  --dataset coco \
  --train-images data/coco2017/train2017 \
  --train-ann data/coco2017/annotations/instances_train2017.json \
  --val-images data/coco2017/val2017 \
  --val-ann data/coco2017/annotations/instances_val2017.json \
  --img-size 320 \
  --init-pop 12 \
  --generations 20 \
  --children 6 \
  --train-steps 100 \
  --pool-mult 4 \
  --device cuda \
  --output outputs/evolution_coco2017/archive.json
```

---

## ⚡ Edge Benchmark, ONNX Export & Testing

```bash
# 1. Profile Params, INT8 MB, Exact Runtime GFLOPs, and Real Latency/FPS
python scripts/benchmark.py --device auto

# 2. Export static-shape ONNX for TensorRT / CoreML / Hailo / NPU
python scripts/export_onnx.py \
  --config configs/morphodet_tiny.yaml \
  --checkpoint outputs/coco2017_morphodet_tiny/best_morphodet.pt \
  --output outputs/morphodet_tiny_v1.onnx

# 3. Run full unit test suite
pytest
```

---

## 🔬 Pretrained Foundation Teachers (DINOv3, DINOv2, HuggingFace, timm)

MorphoDet aligns BOTH its **coarse stride-16 cellular grid** (exact `1:1` spatial match with **DINOv3 patch-16**!) and **fine stride-8 foveated canvas** plus **Apoptosis Vitality Map** with any frozen teacher via `--teacher` (works in both `scripts/train.py` and `scripts/evolve.py`), adding **0 parameters and 0 FLOPs at edge deployment**:

| Backend | `--teacher` CLI Flag Example | Notes |
| :--- | :--- | :--- |
| **Meta DINOv3 (PyTorch Hub)** | `--teacher dinov3_vits16 --teacher-weights /path/to/weights.pth` | Supports `dinov3_vits16`, `dinov3_vitb16`, `dinov3_vitl16`, `dinov3_convnext_small`; add `--teacher-repo` for offline local clone |
| **Meta DINOv3 (HuggingFace)** | `--teacher hf:facebook/dinov3-vits16-pretrain-lvd1689m` | Auto-strips CLS + 4 register tokens (`transformers` required) |
| **Meta DINOv3 / CNN (`timm`)** | `--teacher timm:vit_small_patch16_dinov3.lvd1689m` or `timm:convnext_small.dinov3_lvd1689m` | Also supports any `timm` CNN/ViT (`timm:resnet50`, `timm:convnext_base`, ...) |
| **Meta DINOv2 (PyTorch Hub)** | `--teacher dinov2_vits14` or `dinov2_vitb14_reg` | Auto-resizes input to exact patch-14 multiples (`320→322`, `640→644`) |
| **Offline Synthetic** | `--teacher synthetic` (or `--distill`) | Zero-download PoC / unit test mode |

Programmatic API:
```python
from morphodet import MorphoDet, MorphoGenome
from morphodet.losses import FrozenTeacherDistiller, build_teacher

teacher = build_teacher("dinov3_vits16", weights="/path/to/dinov3_vits16_pretrain.pth")
student = MorphoDet(genome=MorphoGenome(), num_classes=80)
distiller = FrozenTeacherDistiller(teacher=teacher, student_channels=student.genome.channels)
```

---

## 📜 License

Released under the [MIT License](LICENSE).
