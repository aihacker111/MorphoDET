"""Edge profiling (Params, INT8 MB, GFLOPs, Latency) and detection mAP@50 metrics."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from morphodet.losses.box_ops import box_cxcywh_to_xyxy, box_iou


@dataclass
class ModelProfile:
    """Comprehensive edge deployment profile for a MorphoDet organism."""

    total_params: int
    trainable_params: int
    fp32_size_mb: float
    int8_size_mb: float
    gflops: float
    latency_ms: float
    fps: float
    device: str
    img_size: int
    breakdown: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total_params, trainable_params)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_gflops(
    model: nn.Module,
    img_size: int = 640,
    device: torch.device | str = "cpu",
) -> float:
    """Estimate exact Conv2d + Linear GFLOPs (2 * MACs) via lightweight forward hooks.

    Accurately accounts for weight-shared loops (MorphoCell called T_coarse + T_fine
    times and ActiveForagingStep called agent_steps times) and structured Top-K
    sparsity since hooks trigger on the real tensor shapes at runtime.
    """
    macs = [0]
    handles = []

    def conv_hook(module: nn.Conv2d, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        b, c_out, h_out, w_out = output.shape
        c_in = module.in_channels
        kh, kw = module.kernel_size
        groups = module.groups
        macs[0] += b * c_out * h_out * w_out * (c_in // groups) * kh * kw

    def linear_hook(module: nn.Linear, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        num_elements = output.numel() // module.out_features
        macs[0] += num_elements * module.in_features * module.out_features

    def epi_lora_hook(module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        # Count compact low-rank F.conv2d(x->r) + F.conv2d(r->out) MACs inside StepEpigeneticLoRA
        r = getattr(module, "rank", 0)
        if r <= 0:
            return
        b, _, h, w = output.shape
        macs[0] += b * h * w * (module.in_channels * r + r * module.out_channels)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif m.__class__.__name__ == "StepEpigeneticLoRA":
            handles.append(m.register_forward_hook(epi_lora_hook))

    was_training = model.training
    model.eval()
    dev = torch.device(device)
    dummy = torch.randn(1, 3, img_size, img_size, device=dev)
    with torch.no_grad():
        model(dummy)

    for h in handles:
        h.remove()
    if was_training:
        model.train()

    # 1 MAC = 2 FLOPs (multiply + add)
    return float(macs[0] * 2) / 1e9


def measure_latency_ms(
    model: nn.Module,
    img_size: int = 640,
    device: torch.device | str = "cpu",
    warmup: int = 5,
    runs: int = 20,
) -> float:
    """Measure median single-image inference latency in milliseconds."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    dummy = torch.randn(1, 3, img_size, img_size, device=dev)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(warmup):
            model(dummy)
        _sync()

        times_ms: List[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(dummy)
            _sync()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    if was_training:
        model.train()

    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def profile_model(
    model: nn.Module,
    img_size: int = 640,
    device: torch.device | str = "cpu",
    warmup: int = 5,
    runs: int = 20,
) -> ModelProfile:
    """Run full parameter, memory, FLOPs, and latency benchmark on a MorphoDet model."""
    dev = torch.device(device)
    model = model.to(dev)
    total_p, train_p = count_parameters(model)
    gflops = estimate_gflops(model, img_size=img_size, device=dev)
    latency_ms = measure_latency_ms(model, img_size=img_size, device=dev, warmup=warmup, runs=runs)
    breakdown = model.parameter_breakdown() if hasattr(model, "parameter_breakdown") else {"total": total_p}
    return ModelProfile(
        total_params=total_p,
        trainable_params=train_p,
        fp32_size_mb=(total_p * 4.0) / (1024.0 * 1024.0),
        int8_size_mb=(total_p * 1.0) / (1024.0 * 1024.0),
        gflops=gflops,
        latency_ms=latency_ms,
        fps=1000.0 / max(latency_ms, 1e-6),
        device=str(dev),
        img_size=img_size,
        breakdown=breakdown,
    )


@torch.no_grad()
def compute_simple_map50(
    predictions: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, torch.Tensor]],
    iou_threshold: float = 0.5,
) -> float:
    """Lightweight dependency-free mAP@50 evaluator for fast PoC & MAP-Elites fitness."""
    per_class_preds: Dict[int, List[Tuple[float, int, torch.Tensor]]] = {}
    per_class_gt_count: Dict[int, int] = {}
    gt_boxes_by_img_cls: Dict[Tuple[int, int], torch.Tensor] = {}

    for img_idx, tgt in enumerate(targets):
        gt_boxes = box_cxcywh_to_xyxy(tgt["boxes"].detach().cpu())
        gt_labels = tgt["labels"].detach().cpu().tolist()
        for cls_id in set(gt_labels):
            mask = [i for i, c in enumerate(gt_labels) if c == cls_id]
            gt_boxes_by_img_cls[(img_idx, cls_id)] = gt_boxes[mask]
            per_class_gt_count[cls_id] = per_class_gt_count.get(cls_id, 0) + len(mask)

    for img_idx, pred in enumerate(predictions):
        p_boxes = box_cxcywh_to_xyxy(pred["boxes"].detach().cpu())
        p_scores = pred["scores"].detach().cpu().tolist()
        p_labels = pred["labels"].detach().cpu().tolist()
        for box, score, cls_id in zip(p_boxes, p_scores, p_labels):
            per_class_preds.setdefault(cls_id, []).append((score, img_idx, box))

    if not per_class_gt_count:
        return 0.0

    aps: List[float] = []
    for cls_id, n_gt in per_class_gt_count.items():
        preds = per_class_preds.get(cls_id, [])
        if not preds:
            aps.append(0.0)
            continue
        preds.sort(key=lambda x: x[0], reverse=True)
        matched: Dict[Tuple[int, int], List[bool]] = {
            key: [False] * boxes.shape[0]
            for key, boxes in gt_boxes_by_img_cls.items()
            if key[1] == cls_id
        }
        tp = []
        fp = []
        for _, img_idx, box in preds:
            key = (img_idx, cls_id)
            if key not in gt_boxes_by_img_cls:
                tp.append(0.0)
                fp.append(1.0)
                continue
            gt_b = gt_boxes_by_img_cls[key]
            ious, _ = box_iou(box.unsqueeze(0), gt_b)
            best_iou, best_j = ious[0].max(dim=0)
            j = int(best_j.item())
            if float(best_iou.item()) >= iou_threshold and not matched[key][j]:
                matched[key][j] = True
                tp.append(1.0)
                fp.append(0.0)
            else:
                tp.append(0.0)
                fp.append(1.0)

        tp_cum = torch.tensor(tp).cumsum(0)
        fp_cum = torch.tensor(fp).cumsum(0)
        recalls = tp_cum / float(n_gt)
        precisions = tp_cum / (tp_cum + fp_cum + 1e-6)

        # 11-point / all-point precision envelope integration
        mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
        mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
        for i in range(mpre.numel() - 2, -1, -1):
            mpre[i] = torch.maximum(mpre[i], mpre[i + 1])
        idx = torch.where(mrec[1:] != mrec[:-1])[0]
        ap = float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum().item())
        aps.append(ap)

    return sum(aps) / len(aps)
