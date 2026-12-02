# 🧬 MorphoDet v1.0 — Ultra-Tiny Sparse Morphogenetic & Evolutionary Object Detection

[![Version: 1.0.0](https://img.shields.io/badge/version-1.0.0-brightgreen.svg)](#measured-model-profiles-coco-80-classes)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](#installation)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paradigm: Evo-Devo ALife](https://img.shields.io/badge/Paradigm-Evo--Devo%20ALife-8a2be2.svg)](#core-novelty)

> **Rethinking Edge Computer Vision beyond static feed-forward CNNs and Vision Transformers.**  
> **MorphoDet v1.0** replaces multi-stage Backbone–FPN–Head–NMS pipelines with a **single weight-shared Morphogenetic Cell DNA + Endocrine Global Signaling**, **Diversity-Aware Apoptosis Top-K sparsity**, **1→4 biological Mitosis**, **CTM Temporal Neural Synchronization + D-FINE FDR + Differentiable WTA Lateral Inhibition Hunter Agents**, and a **Zero-Cost + BOP-Elites Surrogate MAP-Elites** evolutionary outer loop.  
> 📐 Full mathematical formulations & BibTeX paper citations: [docs/THEORY_AND_ROADMAP.md](docs/THEORY_AND_ROADMAP.md).

---

## ✨ Why MorphoDet?

Current edge detectors (YOLO, RT-DETR, D-FINE, MobileNet) face diminishing returns from two structural bottlenecks:
1. **Static Weight Bloat:** Every layer stores separate weights, inflating parameter count and blowing past on-chip SRAM/L2 cache.
2. **Uniform Dense Compute:** 70–85% of FLOPs are wasted densely processing empty background pixels (sky, road, walls).

Conversely, naive Neural Cellular Automata (NCA) achieve ultra-low parameters via weight sharing, but suffer prohibitive edge latency because they iterate 30–60 steps over the full image.

**MorphoDet reconciles BOTH ultra-tiny size (`< 350K params / ~0.35 MB INT8`) AND ultra-low compute (`~1 GFLOPs` at `640×640`)** through three core Artificial Life principles:

### Core Novelty
1. **Unified Weight-Shared MorphoCell DNA (Stage 1 & Stage 3):**  
   A single compact cellular rule (`~60K–100K params`) governs both coarse peripheral scene understanding and fine high-resolution refinement via **Temporal Gene Expression (step-conditioned FiLM)**. Its weights stay resident in edge SRAM/L2 cache.
2. **Compute-as-Metabolism: Structured Top-K Apoptosis + 1→4 Mitosis (Stage 2):**  
   A lightweight Vitality Head kills 75–85% of background macro-tiles using a **static Top-K budget** (100% ONNX/NPU/TensorRT friendly, zero dynamic shapes) with a **Straight-Through Estimator (STE)** for end-to-end differentiability. Surviving `2×2` coarse tiles divide via **Mitosis** into `4×4` fine stride-8 patches and awaken crisp details from a dormant Retina Cache — forming a biological **Foveated Vision Canvas**.
3. **NMS-Free Competitive Hunter Agents + Evo-Devo MAP-Elites (Stage 4 + Outer Loop):**  
   Instead of dense FPN heads and post-hoc NMS, `N` Hunter Agents spawn on living cells, forage continuously on the foveated canvas (`grid_sample`), and suppress duplicates natively via **Geometry/IoU-Biased Lateral Inhibition**. At the outer loop, **MAP-Elites** evolves cell DNA (`perception_ops`, `mixing_op`, `keep_ratio`, `steps`) while **Frozen Pretrained Teachers** (DINOv2 / ConvNeXt / D-FINE) accelerate inner-loop life training via Feature Trajectory & Vitality Distillation — adding **zero CNN/ViT overhead at inference**.

---

## 🏗️ Architecture Overview

```text
                      INPUT IMAGE [3 x 640 x 640]
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
       ┌─────────────────────────┐   ┌─────────────────────────┐
       │  RETINA STEM (Ngoại vi) │   │ RETINA CACHE (Chi tiết) │
       │  Stride-16 (~10K params)│   │ Stride-8  (~5K params)  │
       │  Out: [96 x 40 x 40]    │   │ Out: [32 x 80 x 80]     │
       └────────────┬────────────┘   │ (Dormant until Mitosis) │
                    │                └────────────┬────────────┘
                    ▼                             │
       ╔═════════════════════════╗                │
       ║  SHARED MORPHOCELL DNA  ║◄───┐ (T_c = 2) │
       ║  Weight-Shared Cellular ║────┘           │
       ║  Rule + Step FiLM (t)   ║                │
       ╚════════════┬════════════╝                │
                    │                             │
                    ▼                             │
       ┌─────────────────────────┐                │
       │ APOPTOSIS GATE (Top-K)  │                │
       │ Vitality [40x40] -> 400 │                │
       │ 2x2 macro-tiles         │                │
       │ ──► Prune 80% bg (STE)  │                │
       │ ──► Keep K=80 tiles     │                │
       └────────────┬────────────┘                │
                    │                             │
                    ▼                             │
       ┌─────────────────────────┐                │
       │   MITOSIS (1 -> 4)      │◄───────────────┘
       │ 80 tiles -> [80,C,4,4]  │  (Gather crisp stride-8
       │ (1,280 foveated cells)  │   details ONLY on Top-K!)
       └────────────┬────────────┘
                    │
                    ▼
       ╔═════════════════════════╗
       ║  SHARED MORPHOCELL DNA  ║◄───┐ (T_f = 3)
       ║  (SAME WEIGHTS REUSED)  ║────┘
       ║  Step FiLM (t = 2..4)   ║
       ╚════════════┬════════════╝
                    │
                    ▼
       ┌─────────────────────────┐
       │ FOVEATED CANVAS [80x80] │  Peripheral coarse context +
       │  + COMPETITIVE AGENTS   │◄───┐ High-res Top-K fovea
       │  N=100 Hunter Agents    │    │ • Active Foraging (grid_sample)
       │  (NMS-free Detection)   │────┘ • Lateral Inhibition (IoU bias)
       └────────────┬────────────┘
                    ▼
       OUTPUT: [B, N, 80] Class Logits + [B, N, 4] Boxes (cx, cy, w, h)
```

### Inside `MorphoCell` DNA (Evolved by MAP-Elites)

```text
          Cell State H(t) [N, C, H, W]
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
     [local_3x3] [dilated_3x3] [sobel/lapl]   ◄── Bio-Inspired Perception Ops
          └──────┬─────┴─────┬──────┘
                 ▼           │
       ┌──────────────────┐  │
       │  Evolved Mixing  │  │  ◄── SwiGLU / GEGLU / MLP-SiLU / Gated-Conv
       └─────────┬────────┘  │
                 ▼           │
       ┌──────────────────┐  │
       │ Gene Expression  │◄─┼──── Step Embedding t ∈ [0..T-1]
       │  γ(t)·ΔH + β(t)  │  │
       └─────────┬────────┘  │
                 ▼           │
                (+)◄─────────┘   H(t+1) = H(t) + α(t)·ΔH
```

---

## 📊 Measured Model Profiles (MorphoDet v1.0, COCO 80 Classes)

Profiled via `python scripts/benchmark.py` (exact runtime FLOPs accounting for weight-shared loops & Top-K sparsity):

| Model | Input | Params | INT8 Size | Exact GFLOPs | Breakdown (Retina / SharedCell / Apoptosis / Agents) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`morphodet_nano` v1.0** | `320×320` | **100,110** | **0.095 MB** | **0.136 G** | `4.4K / 25.4K / 3.4K / 66.9K` |
| **`morphodet_tiny` v1.0** | `640×640` | **227,871** | **0.217 MB** | **1.221 G** | `7.4K / 70.5K / 6.7K / 143.3K` |
| *YOLOv11n (reference)* | `640×640` | *~2,600,000* | *~2.5 MB* | *~6.5 G* | *Static dense CNN + FPN + Head* |

### Empirical Validation Progression (Penn-Fudan Pedestrian, 100% From Scratch, 25 CPU Epochs)

| Version | Key Upgrades (0–3K Inference Params) | Params (INT8) | Unseen `Recall@50` | Unseen `val_mAP@50` (`conf=0.001, Top-100`) |
| :--- | :--- | :---: | :---: | :---: |
| **v0.2** | Local-Peak Repulsion + CDN + VFL + Look-Forward-Twice | 85,774 (0.082 MB) | 91.7% | 0.2611 (26.1%) |
| **v0.2 + WTA** | + Differentiable Class-Aware WTA Lateral Inhibition *(zero-retrain)* | 85,777 (0.082 MB) | 91.7% | 0.3262 (32.6%, **+6.5%**) |
| **v0.3** | + Endocrine Hormonal Context + Dense O2M Aux + Model EMA | 88,929 (0.085 MB) | **92.9%** | **0.3583 (35.8%, +9.7%)** |
| **v1.0** | + CTM Temporal Sync + D-FINE FDR/GO-LSD + DEIM MAL + Diversity Apoptosis + DEQ Equilibrium + Zero-Cost/BOP-Elites | 96–100K (<0.10 MB) | *Ready for full COCO/GPU* | *18/18 unit tests passing* |

---

## 📦 Repository Structure

```text
MorphoDet/
├── configs/
│   ├── morphodet_tiny.yaml         # COCO 80-class 640x640 (~300K params)
│   ├── morphodet_nano.yaml         # Extreme Edge / MCU 320x320 (<150K params)
│   └── evolution_map_elites.yaml   # MAP-Elites outer-loop search config
├── morphodet/
│   ├── genome.py                   # MorphoGenome DNA, validation, mutation, crossover
│   ├── models/
│   │   ├── retina_stem.py          # Stage 0: Dual-branch Retina Stem
│   │   ├── morpho_cell.py          # Stage 1 & 3: Shared MorphoCell DNA + FiLM
│   │   ├── apoptosis.py            # Stage 2: Top-K Apoptosis (STE) + Mitosis + Foveated Canvas
│   │   ├── agents.py               # Stage 4: Competitive Hunter Agents + Lateral Inhibition
│   │   └── detector.py             # Full MorphoDet organism + NMS-free inference API
│   ├── losses/
│   │   ├── box_ops.py              # cxcywh <-> xyxy, IoU, GIoU
│   │   ├── matcher.py              # 1-to-1 Hungarian Bipartite Matcher
│   │   ├── criterion.py            # Focal + L1 + GIoU + Vitality Heatmap + Aux Step Loss
│   │   └── distillation.py         # Frozen CNN/ViT Teacher Feature & Vitality Distillation
│   ├── evolution/
│   │   ├── archive.py              # 2D MAP-Elites Quality-Diversity Archive & Pareto Frontier
│   │   ├── evaluator.py            # Fast Life Proxy Evaluator (Baldwin Effect + Hardware Latency)
│   │   └── engine.py               # Outer-loop EvolutionaryEngine
│   ├── data/
│   │   ├── synthetic.py            # Zero-download Synthetic Multi-Object Dataset for PoC
│   │   └── coco.py                 # Standard COCO-format JSON Dataset Loader
│   └── utils/
│       ├── config.py               # YAML loader
│       ├── metrics.py              # Params, INT8 MB, exact Runtime GFLOPs, Latency & mAP@50
│       └── visualization.py        # Vitality heatmap & Apoptosis survivor plotting
├── scripts/
│   ├── benchmark.py                # Profile Params, INT8 size, GFLOPs, FPS across configs
│   ├── train.py                    # Train on Synthetic PoC or COCO (+ optional Distillation)
│   ├── evolve.py                   # Run MAP-Elites genome evolution & save Pareto frontier
│   └── export_onnx.py              # Static-shape ONNX export for TensorRT / CoreML / NPU
└── tests/                          # Full pytest suite covering genome, STE, losses & evolution
```

---

## 🚀 Installation

```bash
cd MorphoDet
pip install -r requirements.txt
# Optional for COCO images, plotting, ONNX export, and pytest:
pip install -e ".[vision,export,dev]"
```

---

## ⚡ Quickstart

### 1. Edge Benchmark (Params, INT8 Size, Exact GFLOPs, Real Latency)
```bash
python scripts/benchmark.py --device auto
```

### 2. Zero-Download End-to-End PoC Training (with Frozen Teacher Distillation)
```bash
python scripts/train.py \
  --config configs/morphodet_nano.yaml \
  --dataset synthetic \
  --epochs 10 \
  --batch-size 8 \
  --distill
```

### 3. Train on Standard COCO-Format Dataset
```bash
python scripts/train.py \
  --config configs/morphodet_tiny.yaml \
  --dataset coco \
  --train-images /path/to/coco/train2017 \
  --train-ann /path/to/coco/annotations/instances_train2017.json \
  --val-images /path/to/coco/val2017 \
  --val-ann /path/to/coco/annotations/instances_val2017.json \
  --epochs 120 \
  --batch-size 16 \
  --distill
```

### 4. Run MAP-Elites Evo-Devo Architecture Evolution
Discovers the full `(Params × Edge Latency × Accuracy)` Pareto frontier and exports `best_genome.json`:
```bash
python scripts/evolve.py \
  --config configs/evolution_map_elites.yaml \
  --generations 10 \
  --init-pop 8 \
  --children 4
```
Then train any evolved genome directly:
```bash
python scripts/train.py --genome-json outputs/evolution/best_genome.json --dataset coco ...
```

### 5. Export Static-Shape ONNX for Edge / NPU
```bash
python scripts/export_onnx.py \
  --config configs/morphodet_tiny.yaml \
  --output outputs/morphodet_tiny.onnx
```

### 6. Run Test Suite
```bash
pytest
```

---

## 🔬 Plugging in a Pretrained CNN / ViT Teacher (DINOv2, ConvNeXt, D-FINE)

MorphoDet leverages existing pretrained models **strictly during training & evolution** via `PretrainedBackboneTeacher` + `FrozenTeacherDistiller`, keeping edge deployment 100% free of heavy CNN/ViT weights:

```python
import torch
from morphodet import MorphoDet, MorphoGenome
from morphodet.losses import FrozenTeacherDistiller, PretrainedBackboneTeacher

# Wrap any frozen backbone returning [B, C_t, H_t, W_t]
teacher = PretrainedBackboneTeacher(backbone=my_dinov2_or_convnext, out_channels=384)
student = MorphoDet(genome=MorphoGenome(), num_classes=80)
distiller = FrozenTeacherDistiller(teacher=teacher, student_channels=student.genome.channels)

images = torch.randn(2, 3, 640, 640)
outputs = student(images, return_trajectory=True)
distill_losses = distiller(images, outputs)
```

---

## 🗺️ Research Roadmap

- [x] Core Sparse Morphogenetic architecture (Retina Stem, Shared MorphoCell DNA, STE Top-K Apoptosis, 1→4 Mitosis, Foveated Canvas, Lateral Inhibition Hunter Agents)
- [x] Hungarian 1-to-1 matching + Vitality Heatmap supervision + Frozen Teacher Feature/Saliency Distillation
- [x] 2D MAP-Elites Quality-Diversity Evolution Engine + Pareto Archive
- [x] Static-shape ONNX export & full unit test suite
- [ ] Full COCO `train2017` / `val2017` training recipe with DINOv2 / D-FINE-L distillation & EMA
- [ ] Quantization-Aware Training (INT8) + CoreML / TensorRT / Hailo NPU latency benchmarks
- [ ] Temporal video streaming extension (persistent cellular memory `H(t)` across video frames)

---

## 📜 License

Released under the [MIT License](LICENSE).
