"""Exponential Moving Average (EMA) model weights with timm-style warmup and synchronized BN stats."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average shadow copy of model weights and floating buffers.

    Uses smooth rational warmup ``min(base_decay, (1 + u) / (10 + u))`` applied identically
    to both trainable parameters AND floating-point buffers (BatchNorm running_mean/running_var)
    so EMA Conv weights and EMA BatchNorm statistics always stay strictly in phase!
    """

    def __init__(self, model: nn.Module, decay: float = 0.9996, warmup_power: float = 10.0) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.base_decay = float(decay)
        self.warmup_power = float(max(1.0, warmup_power))
        self.updates = 0

    def _current_decay(self) -> float:
        warm = (1.0 + float(self.updates)) / (self.warmup_power + float(self.updates))
        return min(self.base_decay, warm)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self._current_decay()
        alpha = 1.0 - d
        msd = {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}

        fp_groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for k, v in self.ema.state_dict().items():
            src = msd[k.replace("_orig_mod.", "")].detach()
            if v.dtype.is_floating_point:
                key = (v.device, v.dtype)
                pair = fp_groups.get(key)
                if pair is None:
                    fp_groups[key] = ([v], [src])
                else:
                    pair[0].append(v)
                    pair[1].append(src)
            else:
                v.copy_(src)

        for ema_tensors, src_tensors in fp_groups.values():
            torch._foreach_lerp_(ema_tensors, src_tensors, alpha)
