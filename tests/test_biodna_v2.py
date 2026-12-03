"""Unit tests for MorphoCell v2 Bio-DNA, 0.5M/1.0M/2.0M tiers, Rep-fusion, and ImageNet->COCO transfer."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from morphodet.data.imagenet import (
    ImageFolderDataset,
    mixup_cutmix_batch,
    offline_topk_kl_loss,
    soft_target_cross_entropy,
)
from morphodet.genome import MorphoGenome
from morphodet.models import MorphoClassifier, MorphoDet
from morphodet.models.morpho_cell import RepDepthwiseConv
from morphodet.utils.metrics import count_parameters


def test_three_tier_presets_hit_exact_param_budgets():
    budgets = {"micro": 500_000, "pico": 1_000_000, "nano": 2_000_000}
    x_cls = torch.randn(2, 3, 224, 224)
    x_det = torch.randn(1, 3, 128, 128)

    for tier, limit in budgets.items():
        g = MorphoGenome.preset(tier)
        det = MorphoDet(genome=g, num_classes=80)
        det_params, _ = count_parameters(det)
        assert det_params <= limit, f"Tier {tier} exceeded {limit:,d} params: got {det_params:,d}"

        clf = MorphoClassifier(genome=g, num_classes=100, neck_dim=512)
        logits = clf(x_cls)
        assert logits.shape == (2, 100)
        assert torch.isfinite(logits).all()

        out_det = det(x_det)
        assert out_det["pred_logits"].shape == (1, g.num_agents, 80)
        assert torch.isfinite(out_det["pred_boxes"]).all()


def test_rep_depthwise_conv_and_classifier_reparameterize_equivalence():
    torch.manual_seed(0)
    for k in (3, 5, 7):
        layer = RepDepthwiseConv(channels=32, kernel_size=k)
        # Populate non-trivial running stats
        layer.train()
        for _ in range(3):
            _ = layer(torch.randn(2, 32, 16, 16))
        layer.eval()

        x = torch.randn(2, 32, 16, 16)
        with torch.no_grad():
            y_before = layer(x)
        layer.reparameterize()
        with torch.no_grad():
            y_after = layer(x)
        assert torch.allclose(y_before, y_after, atol=1e-4), f"Rep fusion mismatch for k={k}"

    # End-to-end MorphoClassifier deploy_reparameterize() equivalence
    clf = MorphoClassifier(genome=MorphoGenome.preset("micro"), num_classes=10, neck_dim=256)
    clf.train()
    _ = clf(torch.randn(2, 3, 128, 128))
    clf.eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        out_before = clf(x)
    params_before, _ = count_parameters(clf)
    clf.deploy_reparameterize()
    params_after, _ = count_parameters(clf)
    with torch.no_grad():
        out_after = clf(x)
    assert params_after < params_before
    assert torch.allclose(out_before, out_after, atol=1e-4)


def test_v2_biodna_gradients_flow_through_all_mechanisms():
    g = MorphoGenome.preset("micro")
    clf = MorphoClassifier(genome=g, num_classes=10, neck_dim=256)
    x = torch.randn(2, 3, 128, 128)
    logits = clf(x)
    logits.pow(2).mean().backward()

    mc = clf.morpho_cell
    assert mc.mixing.in_proj.weight.grad is not None
    assert mc.mixing.in_proj.step_bias.grad is not None
    assert mc.mixing.epi_in is not None and mc.mixing.epi_in.u.grad is not None
    assert mc.hc_read is not None and mc.hc_read.grad is not None
    assert mc.soft_rec_logits is not None and mc.soft_rec_logits.grad is not None
    assert clf.macro_stage is not None and clf.macro_stage.sh_attn is not None
    assert clf.macro_stage.sh_attn.proj.weight.grad is not None


def test_imagenet_backbone_transfer_to_morphodet_and_bf16_amp(tmp_path: Path):
    g = MorphoGenome.preset("micro")
    clf = MorphoClassifier(genome=g, num_classes=20, neck_dim=256)
    ckpt_path = tmp_path / "best_imagenet.pt"
    torch.save(
        {
            "genome": g.to_dict(),
            "val_top1": 0.72,
            "backbone_state_dict": clf.backbone_state_dict(),
        },
        ckpt_path,
    )

    det = MorphoDet(genome=g, num_classes=80)
    loaded, skipped = det.load_pretrained_backbone(ckpt_path)
    assert len(loaded) > 20
    assert len(skipped) == 0

    # Verify transferred weights match identically
    for k, v in clf.backbone_state_dict().items():
        assert torch.equal(det.state_dict()[k], v)

    # Verify v2 Bio-DNA MorphoDet runs cleanly under BF16 AMP
    x = torch.randn(2, 3, 128, 128)
    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[0.3, 0.7, 0.2, 0.2]]), "labels": torch.tensor([2])},
    ]
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = det(x, return_trajectory=True, targets=targets, use_cdn=True)
        loss = out["pred_logits"].float().pow(2).mean() + out["pred_boxes"].float().pow(2).mean()
    assert torch.isfinite(loss)
    loss.backward()


def test_imagefolder_and_offline_topk_distillation(tmp_path: Path):
    # Create tiny mock ImageNet folder with 2 classes x 3 images
    train_dir = tmp_path / "train"
    for cls_name in ("n0001", "n0002"):
        cdir = train_dir / cls_name
        cdir.mkdir(parents=True)
        for i in range(3):
            arr = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
            Image.fromarray(arr).save(cdir / f"img_{i}.jpg")

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    np.save(logits_dir / "topk_indices.npy", np.array([[0, 1]] * 6, dtype=np.int16))
    np.save(logits_dir / "topk_values.npy", np.array([[2.0, -1.0]] * 6, dtype=np.float16))

    ds = ImageFolderDataset(train_dir, img_size=64, is_train=True, offline_logits_dir=logits_dir)
    assert len(ds) == 6
    assert ds.num_classes == 2
    assert ds.has_offline_logits

    img, label, t_idx, t_val = ds[0]
    assert img.shape == (3, 64, 64)
    assert label in (0, 1)
    assert t_idx.shape == (2,)

    student_logits = torch.randn(4, 10, requires_grad=True)
    mixed_imgs, soft_y, _ = mixup_cutmix_batch(torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]), num_classes=10)
    assert mixed_imgs.shape == (4, 3, 64, 64)
    loss_ce = soft_target_cross_entropy(student_logits, soft_y)
    loss_kd = offline_topk_kl_loss(
        student_logits,
        torch.tensor([[0, 1, 2]] * 4, dtype=torch.int64),
        torch.tensor([[3.0, 1.0, 0.2]] * 4, dtype=torch.float32),
    )
    total = loss_ce + loss_kd
    assert torch.isfinite(total)
    total.backward()
    assert student_logits.grad is not None
