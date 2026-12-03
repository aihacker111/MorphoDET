# MorphoPDE: First-Principles Theory & Research Blueprint

## 1. Core Thesis (Biology × Physics × Mathematics × ALife)

Conventional ultra-tiny detectors stack dozens of distinct convolutional blocks (`C1..Cn`), inflating parameter count and fragmenting design choices. **MorphoPDE** replaces deep static layer stacks with **one continuous physical dynamical system** that develops visual representations in time and **self-evolves its own structural capacity during training**.

| Discipline | Principle in MorphoPDE | Exact Implementation |
| :--- | :--- | :--- |
| **Physics** | Second-order Damped-Wave Reaction-Diffusion PDE | `DampedWaveMorphoPDE` (`v = beta*v + F`, `u = u + dt*v`) |
| **Mathematics** | Perona–Malik Anisotropic Diffusion + Low-Rank Epigenetic Adaptation + Multigrid/AMR | `PeronaMalikDiffusion`, `StepEpigeneticLoRA`, `MultigridBridge`, `AdaptiveMeshRefinement` |
| **Biology** | Morphogenesis, Endocrine Mean-Field Signaling, Apoptosis & 1→4 Mitosis, Planarian Regeneration | `MassActionReaction`, `PDERegenerationHead`, `CompetitiveHunterAgents` |
| **Artificial Life** | Online Ontogenetic Plasticity (Critical Period Self-Evolution → Maturation Crystallization) | `OntogeneticPlasticityController` |

---

## 2. Mathematical Invariants Guaranteed by Construction

1. **Exact Function-Preserving Neurogenesis (`Δloss = 0` at mutation boundary)**
   When a developmental step $t$ expands its epigenetic rank $r_{\text{old}} \to r_{\text{new}}$:
   - New down-projection rows $V_{\text{new}}$ are initialized orthogonally/small while new up-projection columns $U_{\text{new}} \equiv 0$.
   - Existing $U_{\text{old}}$ is rescaled by $\sqrt{r_{\text{new}} / r_{\text{old}}}$ to cancel the $1/\sqrt{r}$ normalization factor.
   - Hence $\Delta W_t = \frac{1}{\sqrt{r_{\text{new}}}} U_{\text{new}} V_{\text{new}} \equiv \frac{1}{\sqrt{r_{\text{old}}}} U_{\text{old}} V_{\text{old}}$ to machine precision (`< 1e-6`).
2. **Exact Function-Preserving Depth Growth**
   Inserting a new developmental step $T \to T+1$ initializes its step size $\Delta t_{\text{new}} = 0$ and damping $\beta_{\text{new}} = 0$, leaving the output trajectory strictly identical until gradients activate the new step.
3. **Strict Parameter Conservation**
   Every online plasticity event enforces $\text{Params}(\text{Detector}) \le B_{\text{tier}}$ (`500K / 1.0M / 2.0M`), guaranteeing hard compliance with edge memory budgets.
4. **Optimizer & EMA Continuity**
   Both `AdamW` first/second moment buffers (`exp_avg`, `exp_avg_sq`) and `ModelEMA` shadow tensors undergo lockstep shape surgery whenever a rank or depth mutates.

---

## 3. Clean Ablation Matrix (CVPR 2027)

Because every component derives from the single Master Equation and is independently toggleable, the paper's ablation table stays crisp and reviewer-proof:

1. **1st-order Euler vs. 2nd-order Damped-Wave Symplectic Integrator** (wave propagation & gradient flow).
2. **Isotropic Diffusion vs. Perona–Malik Anisotropic Conductance** (small-object boundary preservation).
3. **Static Ranks vs. Online Ontogenetic Self-Evolution** (`--no-plasticity` vs. default, logging `plasticity_history.json`).
4. **Without vs. With Planarian PDE Regeneration** (`--regen-weight 0` vs. `--regen-weight 0.20`, zero inference overhead).
5. **Fixed Test-Time Depth vs. Adaptive Homeostatic Extra Steps** (`extra_fine_steps = 0, 1, 2` at inference).
