"""Unit tests for the 12-metric COCO Evaluator (pycocotools + pure-PyTorch fallback)."""

import torch

from morphodet.utils.coco_eval import COCO_METRIC_NAMES, COCOEvaluator


def test_coco_evaluator_perfect_predictions_all_scales():
    ev = COCOEvaluator(annotation_json=None, default_img_size=640)

    # 3 objects across small (<32^2), medium (32^2..96^2), and large (>=96^2) at 640x640
    gt_boxes = torch.tensor(
        [
            [0.10, 0.10, 0.03, 0.03],  # ~19x19 = 361 px^2 (small)
            [0.50, 0.50, 0.10, 0.10],  # 64x64 = 4096 px^2 (medium)
            [0.75, 0.75, 0.25, 0.25],  # 160x160 = 25600 px^2 (large)
        ],
        dtype=torch.float32,
    )
    gt_labels = torch.tensor([0, 1, 2], dtype=torch.int64)

    preds = [
        {
            "boxes": gt_boxes.clone(),
            "scores": torch.tensor([0.95, 0.90, 0.85]),
            "labels": gt_labels.clone(),
        }
    ]
    targets = [
        {
            "boxes": gt_boxes,
            "labels": gt_labels,
            "image_id": torch.tensor(1),
            "orig_size": torch.tensor([640, 640]),
        }
    ]

    ev.update(preds, targets)
    stats, table = ev.summarize()

    for key in COCO_METRIC_NAMES:
        assert key in stats
    assert abs(stats["AP"] - 1.0) < 1e-4
    assert abs(stats["AP50"] - 1.0) < 1e-4
    assert abs(stats["AP75"] - 1.0) < 1e-4
    assert abs(stats["AP_small"] - 1.0) < 1e-4
    assert abs(stats["AP_medium"] - 1.0) < 1e-4
    assert abs(stats["AP_large"] - 1.0) < 1e-4
    assert abs(stats["AR100"] - 1.0) < 1e-4
    assert "IoU=0.50:0.95" in table
    assert "area= small" in table
    assert "area= large" in table


def test_coco_evaluator_empty_predictions():
    ev = COCOEvaluator(annotation_json=None, default_img_size=320)
    preds = [
        {
            "boxes": torch.zeros((0, 4)),
            "scores": torch.zeros((0,)),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }
    ]
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
            "labels": torch.tensor([0], dtype=torch.int64),
            "image_id": torch.tensor(1),
            "orig_size": torch.tensor([320, 320]),
        }
    ]
    ev.update(preds, targets)
    stats, table = ev.summarize()
    assert stats["AP"] == 0.0
    assert stats["AP50"] == 0.0
    assert len(table.splitlines()) == 13
