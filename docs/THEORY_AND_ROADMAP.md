# MorphoDet v1.0 — Mathematical Foundations & Research Roadmap

This document maps every mathematical component of **MorphoDet v1.0** to its peer-reviewed / arXiv foundations across Artificial Life, Neural Cellular Automata, Implicit Deep Learning, NMS-Free Object Detection, and Surrogate-Assisted Quality-Diversity Evolution.

---

## 1. Unified Cellular Dynamics & Temporal Synchronization

### 1.1 Weight-Shared MorphoCell DNA + Endocrine Global Signaling
A single compact rule $f_\theta$ governs both coarse peripheral processing ($t \in [0, T_c)$) and sparse high-resolution foveated refinement ($t \in [T_c, T_c + T_f)$):

$$H^{(t+1)} = H^{(t)} + \alpha_t \cdot \text{FiLM}_t\!\Big(\text{Mix}\!\big(\text{Endocrine}(\text{Percept}(\text{GN}(H^{(t)})))\big)\Big)$$

where the biological **Endocrine Global Broadcast** provides full-image receptive field from Step 1:
$$g(X) = \text{MLP}_{\text{endo}}\!\big([\text{AvgPool}(X);\, \text{MaxPool}(X)]\big), \qquad \text{Endocrine}(X) = X \odot \big(1 + 0.5\tanh(g(X))\big)$$

### 1.2 Temporal Neural Synchronization (CTM-Inspired)
Inspired by **Continuous Thought Machines** (*Sakana AI, arXiv:2505.05522*), each Hunter Agent accumulates cross-step Hebbian synchronization across iterative reasoning steps rather than discarding intermediate trajectory states:

$$S^{(t)} = \rho\, S^{(t-1)} + (1 - \rho)\,(z^{(t)} \odot z^{(t-1)}), \qquad \tilde{z}^{(t)} = \text{LN}\!\big(z^{(t)} + \text{Proj}(\text{LN}(S^{(t)}))\big)$$

### 1.3 Deep Equilibrium Fixed-Point Regularization (DEQDet-Inspired)
Inspired by **DEQDet** (*arXiv:2308.09564*), a zero-inference-cost contraction regularizer encourages `MorphoCell` to converge smoothly to a stable fixed point $H^* = f_\theta(H^*)$:

$$\mathcal{L}_{\text{eq}} = \frac{1}{2}\left(\frac{\|H_{\text{coarse}}^{(T_c)} - H_{\text{coarse}}^{(T_c-1)}\|_2^2}{\|H_{\text{coarse}}^{(T_c-1)}\|_2^2 + \epsilon} + \frac{\|H_{\text{fine}}^{(T_f)} - H_{\text{fine}}^{(T_f-1)}\|_2^2}{\|H_{\text{fine}}^{(T_f-1)}\|_2^2 + \epsilon}\right)$$

This enables **Adaptive Test-Time Compute** (`model(images, extra_fine_steps=k)`) without feature divergence.

---

## 2. Diversity-Aware Apoptosis Gate & 1→4 Mitosis

Inspired by **SMART Pruning** (*arXiv:2403.19969*) and **D2Pruner** (*arXiv:2412.12858*), the Apoptosis Gate prevents a single large foreground object from consuming all $K$ survival slots at the expense of distant small objects (`AP_small`):

$$\text{Redundancy}(u) = \Big\langle \hat{h}_u,\; \text{Norm}\!\big(\text{AvgPool}_{3\times 3}(\hat{h})_u\big) \Big\rangle_+, \qquad \text{Score}(u) = \sigma(v_u) - \beta_{\text{div}} \cdot \text{Redundancy}(u)$$

Top-$K$ macro-tiles are selected statically (100% NPU/ONNX-friendly) with a **Straight-Through Estimator (STE)** gate preserving exact gradient flow into the Vitality Head, followed by $2\times 2 \to 4\times 4$ Mitosis and Retina Cache injection.

---

## 3. Competitive Hunter Agents: D-FINE FDR, DEIM MAL & WTA Inhibition

### 3.1 Fine-Grained Distribution Refinement (FDR) & GO-LSD
Following **D-FINE** (*ICLR Spotlight, arXiv:2410.13842*), each agent maintains a discrete probability distribution $D^{(t)} \in \mathbb{R}^{4 \times (W+1)}$ over support bins $b \in [-2, 2]^{W+1}$:

$$D^{(t)} = D^{(t-1)} + \Delta D^{(t)}, \qquad \delta^{(t)} = \sum_{k=0}^{W} \text{softmax}(D^{(t)})_k \cdot b_k$$
$$\hat{B}^{(t)} = \sigma\!\big(\sigma^{-1}(\hat{B}^{(t-1)}) + \delta^{(t)}\big)$$

During training, **GO-LSD** self-distills the sharpened final distribution $p^{(S)}$ back to earlier agent steps via KL divergence (0 inference cost).

### 3.2 Matchability-Aware Loss (MAL) + Dense O2M Aux + CDN
Following **DEIM** (*CVPR, arXiv:2412.04234*), positive matches with IoU quality $y = (0.25 + 0.75\,\text{IoU})$ receive unit-weighted continuous targets $y^\gamma$, while negatives receive focal suppression $\alpha p^\gamma$. Combined with training-only **Contrastive Denoising (CDN)** and **Dense One-to-Many (O2M) Auxiliary Head**, MorphoDet accelerates convergence without adding a single inference parameter.

### 3.3 Differentiable Class-Aware Winner-Take-All (WTA) Lateral Inhibition
Only 3 learnable scalar parameters $(\tau_{\text{iou}}, \tau_s, \lambda)$ natively suppress overlapping weaker duplicates inside the network while leaving the strongest winning box 100% untouched:

$$\text{Inhib}_{i,c} = \max_{j \neq i} \left( \frac{\text{ReLU}(\text{IoU}_{ij} - \tau_{\text{iou}})}{1 - \tau_{\text{iou}}} \cdot \text{ReLU}\!\left(\tanh\!\left(\frac{s_{j,c} - s_{i,c}}{\tau_s}\right)\right) \right), \qquad \tilde{s}_{i,c} = s_{i,c} - \lambda\,\text{Inhib}_{i,c}$$

---

## 4. Surrogate & Zero-Cost Accelerated MAP-Elites Evolution

Combining **QDO-NAS** (*arXiv:2208.00204*), **BOP-Elites** (*arXiv:2307.09326*), and **ProxyBO** (*arXiv:2110.10423*):
1. Each evolutionary generation spawns a $P\times$ candidate pool via elite crossover and mutation.
2. **Stage-1 Zero-Cost Screening (`< 0.3s`):** Computes training-free **SynFlow** $\log(1 + \sum |\theta \odot \nabla_\theta \mathcal{L}|)$ and **Foveated Expressivity** (channel + spatial log-variance).
3. **Stage-2 BOP-Elites GP Surrogate:** Fits an RBF Gaussian Process over evaluated genome vectors and selects candidates maximizing **Upper Confidence Bound (UCB)** $\mu(g) + \beta \sigma(g)$ for Fast Life proxy training.

---

## 5. References (BibTeX)

```bibtex
@article{darlow2025ctm,
  title={Continuous Thought Machines},
  author={Darlow, Luke and Regan, Ciaran and Risi, Sebastian and Seely, Jeffrey and Jones, Llion},
  journal={arXiv preprint arXiv:2505.05522},
  year={2025}
}

@article{lemke2025octreenca,
  title={OctreeNCA: Single-Pass 184 MP Segmentation on Consumer Hardware},
  author={Lemke, Nick and others},
  journal={arXiv preprint arXiv:2508.06993},
  year={2025}
}

@article{tesfaldet2022vitca,
  title={Attention-based Neural Cellular Automata},
  author={Tesfaldet, Mattie and Brubaker, Marcus A. and Brown, Michael S.},
  journal={arXiv preprint arXiv:2211.01233},
  year={2022}
}

@article{kalkhof2023mednca,
  title={Med-NCA: Robust and Lightweight Segmentation with Neural Cellular Automata},
  author={Kalkhof, John and Gonz{\'a}lez, Camila and Mukhopadhyay, Anirban},
  journal={arXiv preprint arXiv:2302.03473},
  year={2023}
}

@article{peng2024dfine,
  title={D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement},
  author={Peng, Yansong and Li, Hebei and Wu, Peixi and Zhang, Yueyi and Sun, Xiaoyan and Wu, Feng},
  journal={arXiv preprint arXiv:2410.13842},
  year={2024}
}

@article{huang2024deim,
  title={DEIM: DETR with Improved Matching for Fast Convergence},
  author={Huang, Shihua and Lu, Zhichao and Cun, Xiaodong and Yu, Yongjun and Zhou, Xiao and Shen, Xi},
  journal={arXiv preprint arXiv:2412.04234},
  year={2024}
}

@article{wang2023deqdet,
  title={Deep Equilibrium Object Detection},
  author={Wang, Shuai and others},
  journal={arXiv preprint arXiv:2308.09564},
  year={2023}
}

@article{akiba2024evomerge,
  title={Evolutionary Optimization of Model Merging Recipes},
  author={Akiba, Takuya and Shing, Makoto and Tang, Yujin and Sun, Qi and Ha, David},
  journal={arXiv preprint arXiv:2403.13187},
  year={2024}
}

@article{schneider2022qdonas,
  title={Tackling Neural Architecture Search With Quality Diversity Optimization},
  author={Schneider, Lennart and Pfisterer, Florian and Kent, Paul and Branke, Juergen and Bischl, Bernd and Thomas, Janek},
  journal={arXiv preprint arXiv:2208.00204},
  year={2022}
}

@article{kent2023bopelites,
  title={BOP-Elites, a Bayesian Optimisation Approach to Quality Diversity Search with Black-Box descriptor functions},
  author={Kent, Paul and Branke, Juergen},
  journal={arXiv preprint arXiv:2307.09326},
  year={2023}
}
```
