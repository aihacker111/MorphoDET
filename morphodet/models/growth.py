"""Online Developmental Mitosis Growth (Weight-Preserving Micro -> Pico -> Nano).

Enables a single MorphoClassifier / MorphoDet organism to **grow smoothly across tiers**
(e.g. Micro 0.5M -> Pico 1.0M -> Nano 2.0M) during one continuous lifetime WITHOUT discarding
learned representations:
- **Channel Width Mitosis:** Copies learned slices ``[:min_out, :min_in]``, zero-initializes
  newly grown residual output pathways so function is preserved at step 0, and injects tiny
  symmetry-breaking noise on new input pathways so gradients immediately activate new neurons.
- **Depth Mitosis (``T_coarse``, ``T_macro``, ``T_fine``):** Preserves all trained step FiLM,
  branch scales, Hyper-Connections, and Epigenetic LoRA steps while gently initializing new steps.
- **KernelWarehouse & Epigenetic Rank Mitosis:** Clones existing RNA warehouse cells with
  tiny perturbation (Net2Net cell division) and zero-initializes expanded LoRA ``U`` columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from morphodet.genome import MorphoGenome


_ZERO_RESIDUAL_HINTS = (
    "out_proj.weight",
    "out_proj.bias",
    "upsample_proj.weight",
    "upsample_proj.bias",
    "sh_attn.proj.weight",
    "sh_attn.proj.bias",
    "endocrine.net.2.weight",
    "endocrine.net.2.bias",
    "epi_in.u",
    "epi_out.u",
)


def _grow_tensor(
    src: torch.Tensor,
    dst: torch.Tensor,
    param_name: str,
    noise_std: float = 1e-3,
) -> torch.Tensor:
    """Copy overlapping region of ``src`` into a new tensor matching ``dst.shape``."""
    out = dst.detach().clone()
    if src.shape == dst.shape:
        out.copy_(src.to(device=dst.device, dtype=dst.dtype))
        return out

    if src.ndim != dst.ndim:
        return out

    src_c = src.to(device=dst.device, dtype=dst.dtype)
    slices = tuple(slice(0, min(s, d)) for s, d in zip(src_c.shape, dst.shape))

    # Special biological cell division rules for specific Bio-DNA tensors
    if any(hint in param_name for hint in _ZERO_RESIDUAL_HINTS):
        # Zero-init new residual / LoRA U entries -> function-preserving growth!
        out.zero_()
        out[slices] = src_c[slices]
        return out

    if param_name.endswith("step_alpha"):
        out.fill_(0.05)
        out[slices] = src_c[slices]
        return out

    if param_name.endswith("step_gamma"):
        out.fill_(1.0)
        out[slices] = src_c[slices]
        return out

    if param_name.endswith("step_beta"):
        out.zero_()
        out[slices] = src_c[slices]
        return out

    if param_name.endswith("hc_mix"):
        # Initialize newly added developmental steps as exact identity mixing
        k = dst.shape[-1]
        eye = torch.eye(k, device=dst.device, dtype=dst.dtype).unsqueeze(0).expand_as(out)
        out.copy_(eye)
        out[slices] = src_c[slices]
        return out

    if "in_proj.weight" in param_name and src_c.ndim == 3 and dst.ndim == 3:
        # KernelWarehouse cell division: clone existing warehouse tiles into new slots + tiny noise
        m_src, m_dst = src_c.shape[0], dst.shape[0]
        to_min = min(src_c.shape[1], dst.shape[1])
        ti_min = min(src_c.shape[2], dst.shape[2])
        out.normal_(0.0, noise_std)
        for m in range(m_dst):
            src_m = m % m_src
            out[m, :to_min, :ti_min] = src_c[src_m, :to_min, :ti_min]
            if m >= m_src:
                out[m, :to_min, :ti_min] += torch.randn(
                    (to_min, ti_min), device=dst.device, dtype=dst.dtype
                ) * noise_std
        return out

    if param_name.endswith("running_mean") or param_name.endswith("bias"):
        out.zero_()
        out[slices] = src_c[slices]
        return out

    if param_name.endswith("running_var") or param_name.endswith(".weight") and dst.ndim == 1:
        out.fill_(1.0)
        out[slices] = src_c[slices]
        return out

    # General Conv/Linear weight growth: keep existing slice + gentle symmetry-breaking init on new dims
    out.mul_(0.1)
    out[slices] = src_c[slices]
    return out


@torch.no_grad()
def grow_organism_weights(
    parent_state_dict: Dict[str, torch.Tensor],
    child_model: nn.Module,
    noise_std: float = 1e-3,
) -> Tuple[int, int, int]:
    """Transfer & expand weights from a smaller trained organism into a larger ``child_model``.

    Returns:
        ``(exact_copied, grown_tensors, freshly_initialized)``
    """
    child_sd = child_model.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}

    exact_cnt = 0
    grown_cnt = 0
    fresh_cnt = 0

    for name, dst_tensor in child_sd.items():
        if name not in parent_state_dict:
            new_sd[name] = dst_tensor
            fresh_cnt += 1
            continue

        src_tensor = parent_state_dict[name]
        if src_tensor.shape == dst_tensor.shape:
            new_sd[name] = src_tensor.to(device=dst_tensor.device, dtype=dst_tensor.dtype)
            exact_cnt += 1
        elif src_tensor.ndim == dst_tensor.ndim and dst_tensor.is_floating_point():
            new_sd[name] = _grow_tensor(src_tensor, dst_tensor, param_name=name, noise_std=noise_std)
            grown_cnt += 1
        else:
            new_sd[name] = dst_tensor
            fresh_cnt += 1

    child_model.load_state_dict(new_sd, strict=True)
    return exact_cnt, grown_cnt, fresh_cnt


def grow_from_checkpoint(
    checkpoint_path: str | Path,
    child_model: nn.Module,
    map_location: str | torch.device = "cpu",
) -> Tuple[int, int, int, Optional[MorphoGenome]]:
    """Load a smaller trained checkpoint (e.g. Micro 0.5M) and grow it into ``child_model`` (Pico/Nano)."""
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if "ema_state_dict" in ckpt:
        src_sd = ckpt["ema_state_dict"]
    elif "model_state_dict" in ckpt:
        src_sd = ckpt["model_state_dict"]
    elif "backbone_state_dict" in ckpt:
        src_sd = ckpt["backbone_state_dict"]
    else:
        src_sd = ckpt

    parent_genome = MorphoGenome.from_dict(ckpt["genome"]) if "genome" in ckpt else None
    exact, grown, fresh = grow_organism_weights(src_sd, child_model)
    return exact, grown, fresh, parent_genome
