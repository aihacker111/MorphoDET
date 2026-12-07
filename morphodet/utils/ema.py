"""Exponential Moving Average (EMA) model weights with timm-style warmup and fresh BN buffers."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average shadow copy of trainable parameters.

    Uses smooth rational warmup ``min(base_decay, (1 + u) / (10 + u))`` so early epochs
    (Ep 1-15) track fast learning without stale lag, and copies non-parameter buffers
    (e.g. BatchNorm running_mean/running_var) directly to prevent early BN stat lag.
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

        fp_groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for ema_p, src_p in zip(self.ema.parameters(), model.parameters()):
            src = src_p.detach()
            if ema_p.dtype.is_floating_point:
                key = (ema_p.device, ema_p.dtype)
                pair = fp_groups.get(key)
                if pair is None:
                    fp_groups[key] = ([ema_p], [src])
                else:
                    pair[0].append(ema_p)
                    pair[1].append(src)
            else:
                ema_p.copy_(src)

        for ema_tensors, src_tensors in fp_groups.values():
            torch._foreach_lerp_(ema_tensors, src_tensors, alpha)

        # Keep BatchNorm running stats & buffers fresh (zero Ep 1-10 BN lag!)
        for ema_b, src_b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(src_b.detach())
