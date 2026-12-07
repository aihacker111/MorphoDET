"""Comprehensive unit & property tests for LagNet (Lagrangian Vision)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

from morphodet.lagrangian import (
    LagNet,
    LagNetConfig,
    LagNetDetector,
    LagNetLoss,
    apply_2d_rope,
    build_2d_rope_freqs,
)


def _tiny_cfg(num_ticks: int = 3) -> LagNetConfig:
    return LagNetConfig(
        tier="tiny",
        v1_dim=20,
        v2_dim=40,
        v4_dim=64,
        v5_dim=96,
        fine_field_dim=16,
        mid_field_dim=32,
        coarse_field_dim=48,
        particle_dim=64,
        num_heads=4,
        block_depth=2,
        mlp_ratio=2.0,
        head_dim=96,
        init_grid=4,
        num_ticks=num_ticks,
        mitosis_add=4,
        max_particles=48,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )


def test_presets_strict_budget_and_json_roundtrip():
    """Verify pico is strictly 2.0M - 2.5M params & < 0.78G, and all presets round-trip cleanly."""
    bounds = {
        "pico": (2_000_000, 2_500_000, 0.78),
        "nano": (3_000_000, 3_900_000, 1.45),
        "small": (4_500_000, 5_600_000, 2.20),
    }
    for tier, (p_min, p_max, g_max) in bounds.items():
        cfg = LagNetConfig.preset(tier)
        cfg2 = LagNetConfig.from_json(cfg.to_json())
        assert cfg == cfg2
        model = LagNet(config=cfg, num_classes=1000).eval()
        params = model.total_parameter_count()
        gflops = model.estimate_gflops(224)
        assert p_min <= params <= p_max, f"{tier} params={params:,d} outside [{p_min:,d}, {p_max:,d}]"
        assert gflops <= g_max, f"{tier} gflops={gflops:.3f} > {g_max}"
        # Zero BatchNorm inside the recurrent Lagrangian core!
        assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.core.modules())


def test_2d_rope_norm_preservation_and_translation_equivariance():
    """Verify exact 2D Continuous RoPE inner-product shift invariance < 1e-4."""
    torch.manual_seed(0)
    b, h, n, dh = 2, 4, 16, 32
    freqs = build_2d_rope_freqs(dh)
    q = torch.randn(b, h, n, dh)
    k = torch.randn(b, h, n, dh)
    coords = torch.rand(b, n, 2) * 1.4 - 0.7

    q_rot = apply_2d_rope(q, coords, freqs)
    k_rot = apply_2d_rope(k, coords, freqs)
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)

    shift = torch.tensor([0.37, -0.29]).view(1, 1, 2)
    q_shift = apply_2d_rope(q, coords + shift, freqs)
    k_shift = apply_2d_rope(k, coords + shift, freqs)

    dots_orig = torch.einsum("bhid,bhjd->bhij", q_rot, k_rot)
    dots_shift = torch.einsum("bhid,bhjd->bhij", q_shift, k_shift)
    assert (dots_orig - dots_shift).abs().max().item() < 1e-4


def test_end_to_end_gradients_reach_every_parameter():
    """Every single parameter in ImageFieldEncoder, LagrangianBlock, and classifier must get finite non-zero grad."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(num_ticks=3)
    model = LagNet(config=cfg, num_classes=10)
    criterion = LagNetLoss(flow_weight=0.08, eq_weight=0.05, mono_weight=0.03)

    x = torch.randn(2, 3, 128, 128)
    y = torch.tensor([2, 7], dtype=torch.long)
    out = model.forward_lagrangian(x)
    loss, parts = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in parts.values())

    loss.backward()
    zero_grad_names = []
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
        if p.grad.abs().max().item() == 0.0:
            zero_grad_names.append(name)
    assert not zero_grad_names, f"Dead zero-gradient parameters: {zero_grad_names}"


def test_lagrangian_advection_causality_vs_eulerian_ablation():
    """Advecting particles must genuinely move and produce distinct predictions vs static Eulerian grid."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_ticks=3)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_lag = model.forward_lagrangian(x, disable_advection=False)
        out_eul = model.forward_lagrangian(x, disable_advection=True)

    # Eulerian mode keeps zero displacement at every tick
    assert out_eul["mean_speed_seq"].abs().max().item() < 1e-6
    # Lagrangian mode moves particles strictly > 0
    assert out_lag["mean_speed_seq"].mean().item() > 1e-3
    # And changes logits meaningfully
    logit_diff = (out_lag["logits"] - out_eul["logits"]).abs().max().item()
    assert logit_diff > 1e-3, f"Advection had no causal effect (diff={logit_diff})"


def test_adaptive_mitosis_batched_and_unbounded_inference():
    """Verify batched Mitosis (16 -> 20 -> 24) AND unbounded inference-time Mitosis with mitosis_thresh."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(num_ticks=3)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        # Batched fixed-k Mitosis: 16 -> 20 -> 24
        out_b = model.forward_lagrangian(x, num_ticks=3)
        assert out_b["particle_counts"] == [16, 20, 24, 24]
        assert out_b["particle_coords"].shape == (2, 24, 2)

        # Unbounded inference Mitosis with low threshold grows much more than high threshold!
        out_low = model.forward_lagrangian(x, num_ticks=3, mitosis_thresh=0.1, max_particles=48)
        out_high = model.forward_lagrangian(x, num_ticks=3, mitosis_thresh=10.0, max_particles=48)
        assert out_low["particle_coords"].shape[1] > out_high["particle_coords"].shape[1]
        assert out_high["particle_coords"].shape[1] == 16  # Zero splits when threshold is unreachable!


def test_mechanical_equilibrium_halting_without_extra_network():
    """Verify natural equilibrium halting stops early when mean particle speed <= vel_halt_thresh."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(num_ticks=6)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_full = model.forward_lagrangian(x, num_ticks=6, vel_halt_thresh=0.0)
        assert out_full["ticks_used"] == 6

        # High speed threshold -> halts cleanly right at min_halt_ticks=2
        out_early = model.forward_lagrangian(x, num_ticks=6, vel_halt_thresh=1.0, min_halt_ticks=2)
        assert out_early["ticks_used"] == 2
        assert torch.allclose(out_early["sample_ticks"], torch.full((2,), 2.0))


def test_long_horizon_lyapunov_boundedness_and_lesion_recovery():
    """Rolling out to T=24 (8x training horizon!) must stay strictly bounded & finite."""
    torch.manual_seed(19)
    cfg = _tiny_cfg(num_ticks=3)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_long = model.forward_lagrangian(x, num_ticks=24, max_particles=48)
        assert torch.isfinite(out_long["logits"]).all()
        assert torch.isfinite(out_long["particle_states"]).all()
        assert out_long["particle_coords"].abs().max().item() <= 0.9601
        assert out_long["particle_states"].abs().max().item() < 50.0

        # Mid-flight 50% particle state lesion remains finite and valid
        out_lesion = model.forward_lagrangian(x, num_ticks=5, lesion_tick=1, lesion_frac=0.5)
        assert torch.isfinite(out_lesion["logits"]).all()


def test_bf16_kd_optimization_and_coco_detector_1to1_transfer():
    """Verify BF16 stability, Offline Top-K KD optimization step, and 1:1 backbone -> LagNetDetector transfer."""
    torch.manual_seed(23)
    cfg = _tiny_cfg(num_ticks=3)
    clf = LagNet(config=cfg, num_classes=12)
    criterion = LagNetLoss(flow_weight=0.05, distill_alpha=0.5, distill_temp=1.5)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-3)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    t_idx = torch.arange(5).unsqueeze(0).expand(4, -1)
    t_val = torch.randn(4, 5)

    # BF16 forward/backward
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf16 = clf.forward_lagrangian(x)
        loss_bf16, _ = criterion(out_bf16, y, teacher_idx=t_idx, teacher_val=t_val)
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    # 1:1 ImageNet -> COCO backbone transfer (0 missing backbone keys!)
    det = LagNetDetector(config=cfg, num_classes=80)
    miss, unexp = det.backbone.load_backbone_state_dict(clf.backbone_state_dict(), strict=False)
    # Only readout head modules are intentionally excluded from backbone_state_dict
    assert all(k.startswith(("classifier.", "readout_norm.", "readout_expand.")) for k in miss), f"Unexpected missing keys: {miss}"
    assert len(unexp) == 0, f"Unexpected keys on transfer: {unexp}"

    det_out = det(torch.randn(2, 3, 128, 128), use_cdn=False)
    assert det_out["pred_logits"].shape == (2, 32, 80)
    assert det_out["pred_boxes"].shape == (2, 32, 4)
    assert torch.isfinite(det_out["pred_logits"]).all()


def test_train_lagnet_imagenet_synthetic_cli_smoke(tmp_path: Path):
    """End-to-end smoke test of train_lagnet_imagenet.py + checkpoint + metrics.csv + plots."""
    repo_root = Path(__file__).resolve().parents[1]
    save_dir = tmp_path / "lagnet_smoke"
    cfg_path = tmp_path / "tiny_cfg.json"
    cfg_path.write_text(_tiny_cfg(num_ticks=3).to_json(), encoding="utf-8")

    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "train_lagnet_imagenet.py"),
        "--config-json",
        str(cfg_path),
        "--dataset",
        "synthetic",
        "--img-size",
        "96",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--cooldown-epochs",
        "0",
        "--plot-interval",
        "1",
        "--device",
        "cpu",
        "--save-dir",
        str(save_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (save_dir / "best_lagnet.pt").exists()
    assert (save_dir / "last_lagnet.pt").exists()
    assert (save_dir / "metrics.csv").exists()
    assert (save_dir / "plots" / "training_curves.png").exists()
    assert (save_dir / "plots" / "lagnet_dynamics.png").exists()
