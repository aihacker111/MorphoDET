"""Official COCO 12-Metric Evaluator (pycocotools primary + exact pure-PyTorch fallback).

Produces the standard 12-row MS-COCO evaluation table after every validation epoch:
    Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
    Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ]
    Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ]
    Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ]
    Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]
    Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ]
    Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ]
    Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ]
    Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
    Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ]
    Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]
    Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ]

Uses ``pycocotools.cocoeval.COCOeval`` automatically when installed, and seamlessly
falls back to an exact 101-point interpolated pure-PyTorch implementation otherwise.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from morphodet.losses.box_ops import box_cxcywh_to_xyxy, box_iou

COCO_METRIC_NAMES: Tuple[str, ...] = (
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR1",
    "AR10",
    "AR100",
    "AR_small",
    "AR_medium",
    "AR_large",
)

AREA_RANGES: Dict[str, Tuple[float, float]] = {
    "all": (0.0, 1e10),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e10),
}


def format_coco_table(stats: Dict[str, float], backend: str = "pycocotools") -> str:
    """Format the 12 standard MS-COCO evaluation lines identically to ``COCOeval.summarize()``."""
    lines = [
        f" IoU metric: bbox (backend={backend})",
        f" Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = {stats['AP']:6.3f}",
        f" Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = {stats['AP50']:6.3f}",
        f" Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = {stats['AP75']:6.3f}",
        f" Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = {stats['AP_small']:6.3f}",
        f" Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = {stats['AP_medium']:6.3f}",
        f" Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = {stats['AP_large']:6.3f}",
        f" Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = {stats['AR1']:6.3f}",
        f" Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = {stats['AR10']:6.3f}",
        f" Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = {stats['AR100']:6.3f}",
        f" Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = {stats['AR_small']:6.3f}",
        f" Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = {stats['AR_medium']:6.3f}",
        f" Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = {stats['AR_large']:6.3f}",
    ]
    return "\n".join(lines)


class COCOEvaluator:
    """Streaming per-epoch COCO Evaluator supporting both ``pycocotools`` and pure-PyTorch fallback."""

    def __init__(
        self,
        annotation_json: Optional[str | Path] = None,
        idx_to_cat_id: Optional[Dict[int, int]] = None,
        default_img_size: int = 640,
    ) -> None:
        self.annotation_json = Path(annotation_json) if annotation_json else None
        self.idx_to_cat_id = idx_to_cat_id or {}
        self.default_img_size = default_img_size

        self._coco_gt = None
        self._img_id_to_wh: Dict[int, Tuple[float, float]] = {}
        self._use_pycocotools = False

        if self.annotation_json is not None and self.annotation_json.exists():
            with self.annotation_json.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            for info in raw.get("images", []):
                self._img_id_to_wh[int(info["id"])] = (float(info["width"]), float(info["height"]))
            try:
                from pycocotools.coco import COCO

                with contextlib.redirect_stdout(io.StringIO()):
                    self._coco_gt = COCO(str(self.annotation_json))
                self._use_pycocotools = True
            except ImportError:
                self._use_pycocotools = False

        self.reset()

    def reset(self) -> None:
        self._coco_results: List[Dict] = []
        self._eval_img_ids: List[int] = []
        self._fallback_preds: List[Dict[str, torch.Tensor]] = []
        self._fallback_tgts: List[Dict[str, torch.Tensor]] = []
        self._fallback_wh: List[Tuple[float, float]] = []

    def update(
        self,
        predictions: List[Dict[str, torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
    ) -> None:
        """Accumulate one validation batch of predictions and ground-truth targets."""
        for pred, tgt in zip(predictions, targets):
            img_id = int(tgt["image_id"].item()) if "image_id" in tgt else len(self._eval_img_ids) + 1
            if "orig_size" in tgt:
                oh, ow = float(tgt["orig_size"][0].item()), float(tgt["orig_size"][1].item())
            elif img_id in self._img_id_to_wh:
                ow, oh = self._img_id_to_wh[img_id]
            else:
                ow = oh = float(self.default_img_size)

            self._eval_img_ids.append(img_id)
            boxes_cxcywh = pred["boxes"].detach().cpu()
            scores = pred["scores"].detach().cpu()
            labels = pred["labels"].detach().cpu()

            self._fallback_preds.append({"boxes": boxes_cxcywh, "scores": scores, "labels": labels})
            self._fallback_tgts.append(
                {
                    "boxes": tgt["boxes"].detach().cpu(),
                    "labels": tgt["labels"].detach().cpu(),
                }
            )
            self._fallback_wh.append((ow, oh))

            if self._use_pycocotools and boxes_cxcywh.numel() > 0:
                xyxy = box_cxcywh_to_xyxy(boxes_cxcywh)
                x1 = (xyxy[:, 0] * ow).tolist()
                y1 = (xyxy[:, 1] * oh).tolist()
                bw = ((xyxy[:, 2] - xyxy[:, 0]).clamp(min=0.0) * ow).tolist()
                bh = ((xyxy[:, 3] - xyxy[:, 1]).clamp(min=0.0) * oh).tolist()
                sc_list = scores.tolist()
                lb_list = labels.tolist()
                for bx, by, w, h, sc, lb in zip(x1, y1, bw, bh, sc_list, lb_list):
                    cat_id = self.idx_to_cat_id.get(int(lb), int(lb))
                    self._coco_results.append(
                        {
                            "image_id": img_id,
                            "category_id": cat_id,
                            "bbox": [round(bx, 2), round(by, 2), round(w, 2), round(h, 2)],
                            "score": float(sc),
                        }
                    )

    def _summarize_pycocotools(self) -> Tuple[Dict[str, float], str]:
        from pycocotools.cocoeval import COCOeval

        if not self._coco_results:
            zero_stats = {k: 0.0 for k in COCO_METRIC_NAMES}
            return zero_stats, format_coco_table(zero_stats, backend="pycocotools")

        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = self._coco_gt.loadRes(self._coco_results)
            coco_eval = COCOeval(self._coco_gt, coco_dt, iouType="bbox")
            coco_eval.params.imgIds = sorted(set(self._eval_img_ids))
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

        vals = [float(v) for v in coco_eval.stats]
        stats = {name: vals[i] for i, name in enumerate(COCO_METRIC_NAMES)}
        return stats, format_coco_table(stats, backend="pycocotools")

    def _evaluate_class_area_pure(
        self,
        cls_id: int,
        area_min: float,
        area_max: float,
        iou_thresholds: np.ndarray,
        max_dets: int,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Exact COCO-style 101-point AP & AR per class across IoU thresholds for one area range."""
        n_t = len(iou_thresholds)
        gt_by_img: Dict[int, Tuple[torch.Tensor, np.ndarray]] = {}
        n_valid_gt = 0

        for idx, (tgt, (ow, oh)) in enumerate(zip(self._fallback_tgts, self._fallback_wh)):
            if tgt["boxes"].numel() == 0:
                continue
            mask = tgt["labels"] == cls_id
            if not mask.any():
                continue
            b_xyxy = box_cxcywh_to_xyxy(tgt["boxes"][mask]).clone()
            b_xyxy[:, [0, 2]] *= ow
            b_xyxy[:, [1, 3]] *= oh
            areas = ((b_xyxy[:, 2] - b_xyxy[:, 0]).clamp(min=0.0) * (b_xyxy[:, 3] - b_xyxy[:, 1]).clamp(min=0.0)).numpy()
            ignore = (areas < area_min) | (areas >= area_max)
            n_valid_gt += int((~ignore).sum())
            gt_by_img[idx] = (b_xyxy, ignore)

        if n_valid_gt == 0:
            return np.full(n_t, -1.0), np.full(n_t, -1.0), False

        # Collect per-image top-max_dets predictions for this class, then sort globally by score
        all_dt_scores: List[float] = []
        all_dt_tp: List[np.ndarray] = []
        all_dt_ign: List[np.ndarray] = []

        for idx, (pred, (ow, oh)) in enumerate(zip(self._fallback_preds, self._fallback_wh)):
            if pred["boxes"].numel() == 0:
                continue
            mask = pred["labels"] == cls_id
            if not mask.any():
                continue
            dt_scores = pred["scores"][mask]
            dt_boxes = box_cxcywh_to_xyxy(pred["boxes"][mask]).clone()
            dt_boxes[:, [0, 2]] *= ow
            dt_boxes[:, [1, 3]] *= oh

            order = torch.argsort(dt_scores, descending=True)[:max_dets]
            dt_scores = dt_scores[order]
            dt_boxes = dt_boxes[order]
            n_d = dt_boxes.shape[0]
            dt_areas = ((dt_boxes[:, 2] - dt_boxes[:, 0]).clamp(min=0.0) * (dt_boxes[:, 3] - dt_boxes[:, 1]).clamp(min=0.0)).numpy()

            tp_mat = np.zeros((n_d, n_t), dtype=np.float32)
            ign_mat = np.zeros((n_d, n_t), dtype=np.bool_)

            if idx in gt_by_img:
                gt_boxes, gt_ign = gt_by_img[idx]
                # Sort GTs so non-ignored GTs are matched first (exact COCO convention)
                gt_order = np.argsort(gt_ign.astype(np.int32), kind="mergesort")
                gt_boxes = gt_boxes[gt_order]
                gt_ign = gt_ign[gt_order]
                n_g = gt_boxes.shape[0]
                ious, _ = box_iou(dt_boxes, gt_boxes)
                ious_np = ious.numpy()

                gt_matched = np.zeros((n_t, n_g), dtype=np.bool_)
                for d_i in range(n_d):
                    for t_i, thr in enumerate(iou_thresholds):
                        best_iou = thr - 1e-10
                        best_g = -1
                        for g_i in range(n_g):
                            if gt_matched[t_i, g_i]:
                                continue
                            # Once a valid GT is matched, stop scanning ignored GTs
                            if best_g > -1 and not gt_ign[best_g] and gt_ign[g_i]:
                                break
                            if ious_np[d_i, g_i] >= best_iou:
                                best_iou = float(ious_np[d_i, g_i])
                                best_g = g_i
                        if best_g == -1:
                            if dt_areas[d_i] < area_min or dt_areas[d_i] >= area_max:
                                ign_mat[d_i, t_i] = True
                        else:
                            gt_matched[t_i, best_g] = True
                            if gt_ign[best_g]:
                                ign_mat[d_i, t_i] = True
                            else:
                                tp_mat[d_i, t_i] = 1.0
            else:
                out_of_area = (dt_areas < area_min) | (dt_areas >= area_max)
                ign_mat[out_of_area, :] = True

            all_dt_scores.extend(dt_scores.tolist())
            all_dt_tp.append(tp_mat)
            all_dt_ign.append(ign_mat)

        if not all_dt_scores:
            return np.zeros(n_t, dtype=np.float64), np.zeros(n_t, dtype=np.float64), True

        scores_arr = np.asarray(all_dt_scores, dtype=np.float64)
        tp_all = np.concatenate(all_dt_tp, axis=0)    # [D_tot, T]
        ign_all = np.concatenate(all_dt_ign, axis=0)  # [D_tot, T]

        global_order = np.argsort(-scores_arr, kind="mergesort")
        tp_all = tp_all[global_order]
        ign_all = ign_all[global_order]

        rec_thresholds = np.linspace(0.0, 1.0, 101)
        aps = np.zeros(n_t, dtype=np.float64)
        ars = np.zeros(n_t, dtype=np.float64)

        for t_i in range(n_t):
            keep = ~ign_all[:, t_i]
            tp_t = tp_all[keep, t_i]
            if tp_t.size == 0:
                continue
            tp_cum = np.cumsum(tp_t)
            fp_cum = np.cumsum(1.0 - tp_t)
            rc = tp_cum / float(n_valid_gt)
            pr = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            ars[t_i] = float(rc[-1])

            # Precision envelope (monotonically non-increasing)
            pr_env = np.maximum.accumulate(pr[::-1])[::-1]
            inds = np.searchsorted(rc, rec_thresholds, side="left")
            q = np.zeros(101, dtype=np.float64)
            valid = inds < pr_env.size
            q[valid] = pr_env[inds[valid]]
            aps[t_i] = float(np.mean(q))

        return aps, ars, True

    def _summarize_pure_pytorch(self) -> Tuple[Dict[str, float], str]:
        iou_thrs = np.linspace(0.50, 0.95, 10)
        present_classes = sorted(
            {int(c) for tgt in self._fallback_tgts for c in tgt["labels"].tolist()}
        )
        if not present_classes:
            zero_stats = {k: 0.0 for k in COCO_METRIC_NAMES}
            return zero_stats, format_coco_table(zero_stats, backend="builtin-coco")

        def _agg(area_key: str, max_dets: int) -> Tuple[np.ndarray, np.ndarray]:
            amin, amax = AREA_RANGES[area_key]
            ap_list, ar_list = [], []
            for cid in present_classes:
                aps, ars, valid = self._evaluate_class_area_pure(cid, amin, amax, iou_thrs, max_dets)
                if valid:
                    ap_list.append(aps)
                    ar_list.append(ars)
            if not ap_list:
                return np.full(10, -1.0), np.full(10, -1.0)
            return np.mean(ap_list, axis=0), np.mean(ar_list, axis=0)

        ap_all, ar_all_100 = _agg("all", 100)
        ap_s, ar_s = _agg("small", 100)
        ap_m, ar_m = _agg("medium", 100)
        ap_l, ar_l = _agg("large", 100)
        _, ar_all_1 = _agg("all", 1)
        _, ar_all_10 = _agg("all", 10)

        def _mean_or_neg1(arr: np.ndarray) -> float:
            return -1.0 if float(arr[0]) < 0.0 else float(np.mean(arr))

        stats = {
            "AP": _mean_or_neg1(ap_all),
            "AP50": -1.0 if float(ap_all[0]) < 0.0 else float(ap_all[0]),
            "AP75": -1.0 if float(ap_all[5]) < 0.0 else float(ap_all[5]),
            "AP_small": _mean_or_neg1(ap_s),
            "AP_medium": _mean_or_neg1(ap_m),
            "AP_large": _mean_or_neg1(ap_l),
            "AR1": _mean_or_neg1(ar_all_1),
            "AR10": _mean_or_neg1(ar_all_10),
            "AR100": _mean_or_neg1(ar_all_100),
            "AR_small": _mean_or_neg1(ar_s),
            "AR_medium": _mean_or_neg1(ar_m),
            "AR_large": _mean_or_neg1(ar_l),
        }
        return stats, format_coco_table(stats, backend="builtin-coco")

    def summarize(self) -> Tuple[Dict[str, float], str]:
        """Compute all 12 standard COCO metrics and return ``(stats_dict, formatted_table)``."""
        if self._use_pycocotools:
            return self._summarize_pycocotools()
        return self._summarize_pure_pytorch()
