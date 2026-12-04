"""Exponential Moving Average (EMA) model weights for smoother convergence and higher mAP."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average shadow copy of model weights and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.995, tau: float = 150.0) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.base_decay = decay
        self.tau = tau
        self.updates = 0

    def _current_decay(self) -> float:
        return self.base_decay * (1.0 - math.exp(-self.updates / max(self.tau, 1.0)))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self._current_decay()
        alpha = 1.0 - d
        msd = model.state_dict()
        fp_groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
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
