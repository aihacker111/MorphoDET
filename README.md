# MorphoPDE (MorphoDet v2.0)

**Self-Evolving Morphogenetic Reaction-Diffusion PDEs for Sub-Million-Parameter Vision & Object Detection**

MorphoPDE unifies **Artificial Life (ALife)**, **Physics**, and **Mathematics** into **one single first-principles Master Equation** — eliminating ad-hoc multi-branch over-engineering while keeping full COCO2017 NMS-free detectors under **0.5M / 1.0M / 2.0M parameters**.

---

## 1. The Master Equation

All spatial processing across scales ($\Omega_{32} \leftrightarrow \Omega_{16} \xrightarrow{\text{AMR}} \Omega_8$) and developmental steps $t = 1 \dots T$ is governed by **one shared Damped-Wave Reaction-Diffusion PDE**:

$$\frac{\partial^2 u}{\partial t^2} + \gamma(t)\frac{\partial u}{\partial t} = \underbrace{\nabla \cdot \big(g(\|\nabla u\|)\nabla u\big)}_{\text{Perona–Malik Anisotropic Diffusion}} + \underbrace{\mathcal{R}_{\theta(t)}(u, \bar{u})}_{\text{Mass-Action + Epigenetic Low-Rank}}$$

Integrated with a **2nd-order Symplectic Momentum Integrator** ($v_{t} = \beta_t v_{t-1} + F_t$, $u_t = u_{t-1} + \Delta t_t v_t$):

1. **Perona–Malik Diffusion**: Edge-preserving anisotropic conductance `DWConv_7x7(u) * sigmoid(conductance(u))` sharpens object boundaries without blurring small objects.
2. **Mass-Action Reaction + Epigenetic LoRA**: Nonlinear bilinear chemistry `SiLU(p) * q` modulated by global mean-field endocrine signal $\bar{u}$, using a single shared base genome $W_0$ plus per-step low-rank epigenetic adaptation $W_t = W_0 + U_t V_t$ with independent rank $r_t$.
3. **Multigrid + Adaptive Mesh Refinement (AMR)**: Global coupling on $\Omega_{32} \leftrightarrow \Omega_{16}$ followed by biological Apoptosis + 1→4 Mitosis refining only the Top-$K$ high-vitality tiles to $\Omega_8$.
4. **Planarian PDE Regeneration** *(training-only, 0 inference params/FLOPs)*: Masks $40\%$ of the initial field $u_0$ and trains the PDE to self-heal the missing region toward the intact equilibrium field.
5. **Online Ontogenetic Self-Evolution**: During the first 60% of training (*Critical Period*), `OntogeneticPlasticityController` dynamically adapts per-step ranks $r_t$ (Synaptic Pruning + exact zero-spike Neurogenesis), PDE depth $T$, and AMR budget $K$ under a strict parameter conservation law — transferring exact `AdamW` moments and `ModelEMA` weights seamlessly — before crystallizing in the final 40% (*Maturation*).

---

## 2. Model Presets (with Online Plasticity Headroom)

| Tier | Backbone Params | Full Detector Params | Strict Budget | Plasticity Headroom |
| :--- | :---: | :---: | :---: | :---: |
| **`micro`** | 222,020 | **414,203** | $\le 500,000$ | +85,797 |
| **`pico`** | 434,196 | **816,171** | $\le 1,000,000$ | +183,829 |
| **`nano`** | 963,158 | **1,698,541** | $\le 2,000,000$ | +301,459 |

`MorphoPDENet` (ImageNet-1K) and `MorphoPDEDetector` (COCO2017) share **100% identical** backbone state_dict keys (`stem.*`, `pde.*`, `multigrid.*`, `amr.*`), enabling exact 1:1 transfer including self-evolved per-step `step_ranks`.

---

## 3. Repository Layout

```text
morphodet/
├── pde/
│   ├── config.py          # MorphoPDEConfig + micro / pico / nano presets
│   ├── operator.py        # PeronaMalikDiffusion, MassActionReaction, DampedWaveMorphoPDE, Multigrid, AMR
│   ├── plasticity.py      # OntogeneticPlasticityController (online self-evolution + AdamW/EMA surgery)
│   └── organism.py        # MorphoPDENet, MorphoPDEDetector, PDERegenerationHead
├── models/
│   ├── retina_stem.py     # Dual-resolution initial condition stem (Omega_16 + Omega_8 boundary cache)
│   └── agents.py          # NMS-free Interacting Particle Probes (Foraging + Lateral Inhibition + CDN)
├── losses/
│   ├── box_ops.py         # O(N) elementwise IoU/GIoU & box transforms
│   ├── matcher.py         # Hungarian Matcher
│   ├── criterion.py       # MAL + L1/GIoU + GO-LSD + Vitality + Equilibrium + CDN losses
│   └── aux_o2m.py         # Training-only Dense One-to-Many auxiliary supervision
├── data/                  # ImageNet-1K fast loader, COCO2017 loader, DEIM 3-stage augmentations
└── utils/                 # 12-metric COCO evaluator, ModelEMA, profiling, visualization
scripts/
├── extract_imagenet_logits.py   # Offline Top-K teacher logit extractor
├── train_morphopde_imagenet.py  # ImageNet-1K training with Online Plasticity + Planarian Regeneration
├── train_morphopde_coco.py      # COCO2017 fine-tuning with auto-loaded evolved architecture
├── benchmark.py                 # Params / INT8 MB / GFLOPs / Latency / FPS profiler
├── export_onnx.py               # Static-shape ONNX export
└── prepare_*.py                 # Dataset preparation helpers
tests/
├── test_morphopde.py            # Mathematical invariants (zero-spike growth, conservation, 1:1 transfer)
├── test_losses.py               # Losses, matcher, O(N) crowd memory safety
├── test_augmentations.py        # 3-stage augmentation pipeline
└── test_coco_eval.py            # 12-metric COCO evaluator
```

---

## 4. Quickstart Commands

### Install & Test
```bash
pip install -e ".[vision,dev]"
pytest
```

### Stage 1: Extract Offline Top-K Teacher Logits (Optional, Fast KD)
```bash
python scripts/extract_imagenet_logits.py --imagenet-root /path/to/imagenet --teacher convnext_base.fb_in22k_ft_in1k --img-size 224 --top-k 100 --batch-size 256 --output-dir outputs/imagenet_teacher_logits
```

### Stage 2: Train `MorphoPDENet` on ImageNet-1K (Online Self-Evolution + Planarian Regeneration)
```bash
python scripts/train_morphopde_imagenet.py --dataset imagenet --imagenet-root /path/to/imagenet --tier micro --epochs 150 --batch-size 256 --lr 2e-3 --offline-logits-dir outputs/imagenet_teacher_logits --regen-weight 0.20 --amp --amp-dtype bf16 --num-workers 12 --save-dir outputs/morphopde_imagenet_micro
```
*(Ablation flags: `--no-plasticity`, `--regen-weight 0`.)*

### Stage 3: Fine-Tune `MorphoPDEDetector` on COCO2017 (Auto-Loads Self-Evolved Architecture)
```bash
python scripts/train_morphopde_coco.py --dataset coco2017 --coco-root data/coco2017 --tier micro --pretrained-backbone outputs/morphopde_imagenet_micro/best_morphopde.pt --img-size 640 --epochs 120 --batch-size 32 --grad-accum 2 --lr 1.2e-3 --regen-weight 0.15 --amp --amp-dtype bf16 --num-workers 12 --save-dir outputs/morphopde_coco_micro
```

### Benchmark & Export ONNX
```bash
python scripts/benchmark.py --tiers micro pico nano --img-size 640
python scripts/export_onnx.py --tier micro --img-size 640 --output outputs/morphopde_micro.onnx
```
