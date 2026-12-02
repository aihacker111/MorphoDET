"""Unit tests for MorphoDet SOTA detection augmentation pipeline (DEIM/D-FINE 3-stage)."""

import random

import numpy as np
import pytest
import torch

from morphodet.data.augmentations import (
    AugmentConfig,
    DetectionAugmenter,
    mixup_pair,
    mosaic4,
    random_horizontal_flip,
    random_iou_crop,
    random_photometric_distort,
    random_zoom_out,
)


def _dummy_sample(h: int = 240, w: int = 320):
    img = np.random.rand(h, w, 3).astype(np.float32)
    boxes = np.array([[40.0, 30.0, 140.0, 160.0], [180.0, 90.0, 290.0, 220.0]], dtype=np.float32)
    labels = np.array([0, 3], dtype=np.int64)
    return img, boxes, labels


def test_mosaic4_preserves_valid_boxes_and_increases_density():
    rng = random.Random(42)
    samples = [_dummy_sample() for _ in range(4)]
    canvas, boxes, labels = mosaic4(samples, out_size=320, rng=rng)
    assert canvas.shape == (320, 320, 3)
    assert canvas.min() >= 0.0 and canvas.max() <= 1.0
    assert boxes.shape[0] == labels.shape[0]
    assert boxes.shape[0] >= 2
    assert (boxes[:, 2] > boxes[:, 0]).all()
    assert (boxes[:, 3] > boxes[:, 1]).all()
    assert boxes.min() >= 0.0 and boxes.max() <= 320.0


def test_mixup_zoomout_ioucrop_photometric_and_flip():
    rng = random.Random(7)
    img1, b1, l1 = _dummy_sample(320, 320)
    img2, b2, l2 = _dummy_sample(320, 320)

    # MixUp merges both target sets
    m_img, m_b, m_l = mixup_pair(img1, b1, l1, img2, b2, l2, rng=rng)
    assert m_img.shape == (320, 320, 3)
    assert m_b.shape[0] == b1.shape[0] + b2.shape[0]
    assert m_l.shape[0] == l1.shape[0] + l2.shape[0]

    # ZoomOut expands canvas and shifts boxes cleanly
    z_img, z_b, z_l = random_zoom_out(img1, b1, l1, max_scale=1.8, rng=rng)
    assert z_img.shape[0] > 320 and z_img.shape[1] > 320
    assert z_b.shape == b1.shape and z_l.shape == l1.shape

    # RandomIoUCrop keeps valid boxes inside cropped canvas
    c_img, c_b, c_l = random_iou_crop(img1, b1, l1, rng=rng)
    assert c_b.shape[0] == c_l.shape[0]
    if c_b.shape[0] > 0:
        assert (c_b[:, 2] > c_b[:, 0]).all()
        assert (c_b[:, 3] > c_b[:, 1]).all()

    # Photometric stays in [0, 1]
    p_img = random_photometric_distort(img1, AugmentConfig.from_preset("strong"), rng=rng)
    assert p_img.shape == img1.shape
    assert p_img.min() >= 0.0 and p_img.max() <= 1.0

    # Horizontal flip roundtrips identically
    f_img, f_b = random_horizontal_flip(img1, b1)
    f2_img, f2_b = random_horizontal_flip(f_img, f_b)
    assert np.allclose(f2_img, img1)
    assert np.allclose(f2_b, b1)


def test_detection_augmenter_three_stage_schedule():
    aug = DetectionAugmenter(img_size=320, config=AugmentConfig.from_preset("strong"), seed=11)

    for stage in ("warmup", "dense", "finetune", "eval"):
        aug.set_stage(stage)
        if stage in ("warmup", "finetune", "eval"):
            assert aug.active_config.mosaic_prob == 0.0
            assert aug.active_config.mixup_prob == 0.0
        else:
            assert aug.active_config.mosaic_prob > 0.0

        img, b, l = _dummy_sample()
        img_t, boxes_t, labels_t = aug(img, b, l, sample_fn=_dummy_sample)
        assert img_t.shape == (3, 320, 320)
        assert torch.isfinite(img_t).all()
        assert boxes_t.ndim == 2 and boxes_t.shape[1] == 4
        assert boxes_t.shape[0] == labels_t.shape[0]
        if boxes_t.numel() > 0:
            assert boxes_t.min().item() >= 0.0
            assert boxes_t.max().item() <= 1.0


def test_invalid_preset_raises():
    with pytest.raises(ValueError):
        AugmentConfig.from_preset("invalid_preset")
