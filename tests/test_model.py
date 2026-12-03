"""Unit tests for MorphoDet forward pass, STE gradient flow, weight sharing, and param budgets."""

import random

import pytest
import torch

from morphodet.genome import MorphoGenome
from morphodet.models.detector import MorphoDet
from morphodet.utils.metrics import count_parameters, estimate_gflops


def test_morphodet_tiny_forward_shapes_and_budget():
    genome = MorphoGenome(
        channels=96,
        fine_stem_channels=32,
        coarse_steps=2,
        fine_steps=3,
        keep_ratio=0.20,
        num_agents=100,
        agent_steps=2,
    )
    model = MorphoDet(genome=genome, num_classes=80)
    total_params, trainable_params = count_parameters(model)
    assert total_params == trainable_params
    assert total_params < 450_000, f"Expected ultra-tiny budget (<450K), got {total_params}"

    x = torch.randn(2, 3, 640, 640)
    out = model(x, return_trajectory=True)

    assert out["pred_logits"].shape == (2, 100, 80)
    assert out["pred_boxes"].shape == (2, 100, 4)
    assert out["vitality_logits"].shape == (2, 1, 40, 40)
    assert out["top_indices"].shape == (2, 80)  # 20% of 20x20 = 400 macro-tiles
    assert out["foveated_features"].shape == (2, 96, 80, 80)
    assert len(out["trajectory"]) == 2
    assert len(out["aux_outputs"]) == 2  # initial spawn enc_output + intermediate agent step

    # Boxes must stay strictly in [0, 1]
    assert out["pred_boxes"].min().item() >= 0.0
    assert out["pred_boxes"].max().item() <= 1.0


def test_end_to_end_gradient_flow_through_ste_apoptosis():
    genome = MorphoGenome(channels=48, fine_stem_channels=16, coarse_steps=2, fine_steps=2, num_agents=32)
    model = MorphoDet(genome=genome, num_classes=10)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)

    # Pure detection loss (no explicit vitality supervision) must still backprop into vitality_head via STE!
    loss = out["pred_logits"].sum() + out["pred_boxes"].sum()
    loss.backward()

    # Check gradients reach Stage 0 (Retina), Stage 1/3 (MorphoCell), Stage 2 (VitalityHead via STE), Stage 4 (Agents)
    assert model.retina.entry[0].weight.grad is not None
    assert model.morpho_cell.mixing.in_proj.weight.grad is not None
    assert model.morpho_cell.endocrine.net[-1].weight.grad is not None
    assert model.apoptosis.vitality_head[-1].weight.grad is not None
    assert model.apoptosis.vitality_head[-1].weight.grad.abs().sum().item() > 0.0
    assert model.agents.init_wh_head[-1].weight.grad is not None
    assert model.agents.init_wh_head[-1].weight.grad.abs().sum().item() > 0.0
    assert model.agents.sync_proj[-1].weight.grad is not None
    assert model.agents.box_dist_head[-1].weight.grad is not None
    assert model.agents.cls_head.weight.grad is not None


def test_random_evolved_genomes_build_and_run():
    rng = random.Random(7)
    x = torch.randn(1, 3, 128, 128)
    for _ in range(10):
        g = MorphoGenome.random(rng)
        model = MorphoDet(genome=g, num_classes=20)
        out = model(x)
        assert out["pred_logits"].shape == (1, g.num_agents, 20)
        assert out["pred_boxes"].shape == (1, g.num_agents, 4)


def test_invalid_resolution_raises():
    model = MorphoDet(genome=MorphoGenome(channels=48, num_agents=16), num_classes=5)
    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 100, 100))


def test_gflops_estimation_accounts_for_sparsity():
    g_sparse = MorphoGenome(channels=64, keep_ratio=0.15, coarse_steps=2, fine_steps=3, num_agents=64)
    g_dense = MorphoGenome(channels=64, keep_ratio=0.80, coarse_steps=2, fine_steps=3, num_agents=64)
    f_sparse = estimate_gflops(MorphoDet(g_sparse, num_classes=80), img_size=320)
    f_dense = estimate_gflops(MorphoDet(g_dense, num_classes=80), img_size=320)
    assert f_sparse < f_dense


def test_cdn_attention_isolation_zero_gt_leakage():
    """Verify matching predictions are 100% invariant to CDN GT targets (no leakage)."""
    torch.manual_seed(0)
    genome = MorphoGenome(channels=48, fine_stem_channels=16, num_agents=24, agent_steps=2)
    model = MorphoDet(genome=genome, num_classes=5)
    model.train()

    x = torch.randn(1, 3, 128, 128)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.25, 0.75, 0.15, 0.15]]),
            "labels": torch.tensor([1, 2], dtype=torch.int64),
        }
    ]

    with torch.no_grad():
        out_no_cdn = model(x, targets=None, use_cdn=False)
        out_with_cdn = model(x, targets=targets, use_cdn=True, num_dn_groups=3)

    assert out_no_cdn["dn_outputs"] is None
    assert out_with_cdn["dn_outputs"] is not None
    assert torch.allclose(out_no_cdn["pred_logits"], out_with_cdn["pred_logits"], atol=1e-5)
    assert torch.allclose(out_no_cdn["pred_boxes"], out_with_cdn["pred_boxes"], atol=1e-5)


def test_wta_lateral_inhibition_preserves_winner_and_suppresses_duplicates():
    """Verify WTA leaves the strongest box untouched while suppressing overlapping duplicates."""
    from morphodet.models.agents import WTALateralInhibition

    wta = WTALateralInhibition(init_iou_thresh=0.45, init_temp=0.15, init_strength=5.0)
    boxes = torch.tensor([[[0.5, 0.5, 0.3, 0.6], [0.51, 0.5, 0.3, 0.6], [0.15, 0.5, 0.2, 0.5]]])
    logits = torch.tensor([[[1.0], [0.6], [0.8]]])  # Box 0 wins over overlapping Box 1; Box 2 is separate
    out = wta(logits, boxes)
    assert torch.isclose(out[0, 0, 0], logits[0, 0, 0], atol=1e-6)  # Winner untouched
    assert torch.isclose(out[0, 2, 0], logits[0, 2, 0], atol=1e-6)  # Non-overlapping untouched
    assert out[0, 1, 0].item() < logits[0, 1, 0].item() - 2.0      # Duplicate strongly suppressed


def test_model_ema_tracks_weights():
    from morphodet.utils.ema import ModelEMA

    model = MorphoDet(genome=MorphoGenome(channels=48, num_agents=16), num_classes=5)
    ema = ModelEMA(model, decay=0.9, tau=1.0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    p_orig = next(model.parameters())
    p_ema = next(ema.ema.parameters())
    assert not torch.allclose(p_orig, p_ema)
    assert torch.isfinite(p_ema).all()


def test_adaptive_test_time_compute_steps():
    """Verify DEQDet/CTM-inspired extra_fine_steps runs cleanly using the exact same shared DNA."""
    genome = MorphoGenome(channels=48, fine_stem_channels=16, coarse_steps=2, fine_steps=2, num_agents=24)
    model = MorphoDet(genome=genome, num_classes=5).eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out_base = model(x, extra_fine_steps=0)
        out_more = model(x, extra_fine_steps=2)
    assert out_base["pred_boxes"].shape == out_more["pred_boxes"].shape
    assert torch.isfinite(out_more["pred_boxes"]).all()
    assert torch.isfinite(out_more["equilibrium_residual"])


def test_amp_bfloat16_and_fp16_safety():
    """Verify full training step under BF16 autocast + FP16 attention mask / mixed-dtype safety."""
    from morphodet.losses.aux_o2m import DenseO2MAuxHead
    from morphodet.losses.criterion import MorphoDetCriterion
    from morphodet.losses.distillation import FrozenTeacherDistiller, SyntheticTeacher
    from morphodet.models.agents import LateralInhibitionLayer

    genome = MorphoGenome(
        channels=48,
        fine_stem_channels=16,
        coarse_steps=2,
        fine_steps=2,
        num_agents=24,
        agent_steps=2,
    )
    model = MorphoDet(genome=genome, num_classes=10)
    criterion = MorphoDetCriterion(num_classes=10)
    o2m_head = DenseO2MAuxHead(in_channels=48, num_classes=10)
    distiller = FrozenTeacherDistiller(teacher=SyntheticTeacher(out_channels=64), student_channels=48)

    x = torch.randn(2, 3, 128, 128)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.25, 0.25], [0.2, 0.7, 0.15, 0.2]]),
            "labels": torch.tensor([1, 4], dtype=torch.int64),
        },
        {
            "boxes": torch.tensor([[0.6, 0.4, 0.3, 0.3]]),
            "labels": torch.tensor([2], dtype=torch.int64),
        },
    ]

    # 1. Full BF16 AMP forward + Criterion + O2M + Distillation + backward
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(x, return_trajectory=True, targets=targets, use_cdn=True, num_dn_groups=2)
        losses = criterion(out, targets)
        o2m_losses = o2m_head(out["foveated_features"], targets)
        distill_losses = distiller(x, out)
        total_loss = losses["loss_total"] + o2m_losses["loss_o2m"] + distill_losses["loss_distill"]

    assert torch.isfinite(total_loss)
    total_loss.backward()

    # 2. Explicit FP16 check for LateralInhibitionLayer masked_fill (must not overflow c10::Half)
    inhib = LateralInhibitionLayer(channels=48, num_heads=4).half()
    z_fp16 = torch.randn(2, 16, 48, dtype=torch.float16)
    boxes_fp16 = torch.rand(2, 16, 4, dtype=torch.float16).clamp(0.05, 0.95)
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[:8, 8:] = True
    mask[8:, :8] = True
    with torch.no_grad():
        z_out = inhib(z_fp16, boxes_fp16, attn_mask=mask)
    assert z_out.dtype == torch.float16
    assert torch.isfinite(z_out).all()
