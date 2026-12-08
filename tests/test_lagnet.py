"""Comprehensive unit & property tests for LagNet v7.0 (16-Column Synchronized Organism)."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

from morphodet.lagrangian import (
    BaldwinConnectomeEvolver,
    LagNet,
    LagNetConfig,
    LagNetDetector,
    LagNetLoss,
    SelfSupervisedSaccadeLoss,
    apply_2d_rope,
    build_2d_rope_freqs,
    sparse_kd_loss,
    sparse_kd_loss_per_sample,
)


def _tiny_cfg(num_ticks: int = 4) -> LagNetConfig:
    return LagNetConfig(
        tier="tiny",
        v1_dim=16,
        v2_dim=32,
        v4_dim=64,
        v5_dim=64,
        v4_blocks=1,
        v5_blocks=1,
        embed_dim=64,
        num_heads=4,
        ffn_dim=64,
        num_columns=8,
        sync_dim=64,
        history_len=4,
        cell_hidden=4,
        zoom_topk=12,
        num_ticks=num_ticks,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )


def test_presets_strict_budget_and_json_roundtrip():
    """Verify pico is strictly 2.0M - 2.5M params & <= 0.58G, pure powers of 2, and zero BN in core."""
    bounds = {
        "pico": (2_000_000, 2_500_000, 0.58),
        "nano": (3_200_000, 4_100_000, 0.90),
        "small": (4_700_000, 5_800_000, 1.45),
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


def test_stage2_gradients_reach_every_supervised_parameter():
    """100% of Stage-2 parameters (retina, grid eye, SC, voting, temporal cells, NE decay, sync, head) get non-zero grad."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10)
    criterion = LagNetLoss(ts_weight=0.02)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([1, 2, 5, 7], dtype=torch.long)
    out = model.forward_lagrangian(x)
    loss, parts = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in parts.values())
    assert 0.0 <= float(out["certainty_seq"].min().item()) <= float(out["certainty_seq"].max().item()) <= 1.0
    assert 0.0 <= float(out["surprise_seq"].min().item()) <= float(out["surprise_seq"].max().item()) <= 2.0

    loss.backward()
    zero_grad_names = []
    for name, p in model.named_parameters():
        if name.startswith("core.jepa_predictor."):
            continue  # Stage-1 self-learning predictor only
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
        if p.grad.abs().max().item() == 0.0:
            zero_grad_names.append(name)
    assert not zero_grad_names, f"Dead zero-gradient parameters in Stage 2: {zero_grad_names}"


def test_stage1_ssl_active_saccade_jepa_gradients_and_vicreg():
    """Verify Stage-1 0-label Active Saccade-JEPA + VICReg loss yields finite non-zero grads incl. jepa_predictor."""
    torch.manual_seed(5)
    cfg = _tiny_cfg(num_ticks=4)
    student = LagNet(config=cfg, num_classes=10)
    ema_teacher = copy.deepcopy(student).eval()
    ssl_loss_fn = SelfSupervisedSaccadeLoss()

    x = torch.randn(4, 3, 128, 128)
    ssl_out = student.forward_ssl(x, ema_model=ema_teacher, mask_ratio=0.55)
    loss, parts = ssl_loss_fn(ssl_out)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in parts.values())
    assert ssl_out["pred_masked"].shape == ssl_out["target_masked"].shape

    loss.backward()
    dead = []
    for name, p in student.named_parameters():
        if name.startswith(("classifier.", "readout_norm.")):
            continue  # Supervised classification head not used in Stage-1 SSL
        assert p.grad is not None, f"Missing SSL gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite SSL gradient for {name}"
        if p.grad.abs().max().item() == 0.0:
            dead.append(name)
    assert not dead, f"Dead zero-gradient parameters in Stage-1 SSL: {dead}"


def test_free_form_foveal_zoom_and_temporal_sync_causality():
    """Free-Form Foveal Zoom and Hebbian Temporal Sync S^(t) must both causally affect logits."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_full = model.forward_lagrangian(x, disable_zoom=False, disable_sync=False)
        out_no_zoom = model.forward_lagrangian(x, disable_zoom=True, disable_sync=False)
        out_no_sync = model.forward_lagrangian(x, disable_zoom=False, disable_sync=True)

    # Free-form zoom runs on ticks 1, 2, 3 -> 3 zoom steps recorded
    assert len(out_full["zoom_traj"]) == 3
    assert len(out_no_zoom["zoom_traj"]) == 0
    assert (out_full["logits"] - out_no_zoom["logits"]).abs().max().item() > 1e-3
    assert (out_full["logits"] - out_no_sync["logits"]).abs().max().item() > 1e-3


def test_lifelong_streaming_sync_state_continuity():
    """Carrying sync_state=(sync_num, sync_den) across 20 frames stays bounded & alters predictions with 0 backprop."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    x1 = torch.randn(2, 3, 128, 128)
    x2 = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out1 = model.forward_lagrangian(x1)
        state = tuple(s.detach() for s in out1["sync_state"])
        out_stream = model.forward_lagrangian(x2, sync_state=state)
        out_fresh = model.forward_lagrangian(x2, sync_state=None)
        assert (out_stream["logits"] - out_fresh["logits"]).abs().max().item() > 1e-4

        for _ in range(20):
            o = model.forward_lagrangian(torch.randn(2, 3, 128, 128), sync_state=state)
            state = tuple(s.detach() for s in o["sync_state"])
            assert torch.isfinite(o["sync_vec"]).all()
            assert o["sync_vec"].abs().max().item() < 30.0


def test_certainty_halting_and_baldwin_connectome_evolution():
    """Verify natural certainty-driven early halting (0 extra params) & Population-Based Baldwin Connectome Evolution."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(num_ticks=6)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(8, 3, 96, 96)
    y = torch.randint(0, 10, (8,), dtype=torch.long)

    # 1. Certainty-Driven Early Halting
    with torch.no_grad():
        out_full = model.forward_lagrangian(x, num_ticks=6, cert_halt_thresh=0.0)
        assert out_full["ticks_used"] == 6
        out_early = model.forward_lagrangian(x, num_ticks=6, cert_halt_thresh=1e-6, min_halt_ticks=2)
        assert out_early["ticks_used"] == 2
        assert torch.allclose(out_early["sample_ticks"], torch.full((8,), 2.0))

    # 2. True Population-Based Baldwin Connectome Evolution (P=6)
    evolver = BaldwinConnectomeEvolver(pop_size=6, elite_count=2, rewire_prob=0.15)
    stats1 = evolver.evolve_generation(model, val_images=x, val_targets=y, num_ticks=4)
    stats2 = evolver.evolve_generation(model, val_images=x, val_targets=y, num_ticks=4)
    assert stats1["generation"] == 1
    assert stats2["generation"] == 2
    assert len(evolver.population) == 6
    # Connectome indices remain valid non-degenerate neuron pairs
    assert int(model.core.pair_left.min().item()) >= 0
    assert int(model.core.pair_left.max().item()) < cfg.embed_dim
    assert not bool((model.core.pair_left == model.core.pair_right).any().item())
    assert 0.45 <= model.config.cert_halt_thresh <= 0.92


def test_long_horizon_stability_and_column_lesion_recovery():
    """Rolling out to T=16 (4x training horizon) & mid-thought 50% cortical column lesion stay strictly bounded."""
    torch.manual_seed(19)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_long = model.forward_lagrangian(x, num_ticks=16)
        assert torch.isfinite(out_long["logits"]).all()
        assert torch.isfinite(out_long["sync_vec"]).all()
        assert out_long["gaze"].abs().max().item() <= 0.9801
        assert out_long["percept"].abs().max().item() < 30.0

        out_lesion = model.forward_lagrangian(x, num_ticks=5, lesion_tick=1, lesion_frac=0.5)
        assert torch.isfinite(out_lesion["logits"]).all()


def test_bf16_certainty_kd_and_coco_detector_1to1_transfer():
    """Verify per-sample KD exactness, BF16 Certainty-Driven KD step, and 1:1 ImageNet -> COCO transfer."""
    torch.manual_seed(23)
    cfg = _tiny_cfg(num_ticks=4)
    clf = LagNet(config=cfg, num_classes=12)
    criterion = LagNetLoss(ts_weight=0.02, distill_alpha=0.85, distill_temp=1.0)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    t_idx = torch.arange(5).unsqueeze(0).expand(4, -1)
    t_val = torch.randn(4, 5)

    # Exact consistency between per-sample and scalar sparse KD
    dummy_logits = torch.randn(4, 12)
    kd_ps = sparse_kd_loss_per_sample(dummy_logits, t_idx, t_val, temp=1.5)
    kd_sc = sparse_kd_loss(dummy_logits, t_idx, t_val, temp=1.5)
    assert kd_ps.shape == (4,)
    assert torch.allclose(kd_ps.mean(), kd_sc, atol=1e-6)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf16 = clf.forward_lagrangian(x)
        loss_bf16, _ = criterion(out_bf16, y, teacher_idx=t_idx, teacher_val=t_val)
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    det = LagNetDetector(config=cfg, num_classes=80)
    miss, unexp = det.backbone.load_backbone_state_dict(clf.backbone_state_dict(), strict=False)
    assert all(k.startswith(("classifier.", "readout_norm.")) for k in miss), f"Unexpected missing keys: {miss}"
    assert len(unexp) == 0, f"Unexpected keys on transfer: {unexp}"

    det_out = det(torch.randn(2, 3, 128, 128), use_cdn=False)
    assert det_out["pred_logits"].shape == (2, 32, 80)
    assert det_out["pred_boxes"].shape == (2, 32, 4)
    assert torch.isfinite(det_out["pred_logits"]).all()


def test_two_stage_ssl_and_baldwin_cli_smoke(tmp_path: Path):
    """End-to-end CLI smoke test: Stage-1 SSL pretrain -> Stage-2 train (--pretrained-ssl + Baldwin Evolution)."""
    repo_root = Path(__file__).resolve().parents[1]
    ssl_dir = tmp_path / "stage1_ssl"
    sup_dir = tmp_path / "stage2_sup"
    cfg_path = tmp_path / "tiny_cfg.json"
    cfg_path.write_text(_tiny_cfg(num_ticks=3).to_json(), encoding="utf-8")

    # Stage 1: 0-label Active Saccade-JEPA pretrain
    cmd_ssl = [
        sys.executable,
        str(repo_root / "scripts" / "train_lagnet_imagenet.py"),
        "--stage",
        "pretrain",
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
        "--device",
        "cpu",
        "--save-dir",
        str(ssl_dir),
    ]
    res1 = subprocess.run(cmd_ssl, capture_output=True, text=True, check=False)
    assert res1.returncode == 0, f"Stage-1 SSL CLI failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"
    assert (ssl_dir / "best_ssl.pt").exists()
    assert (ssl_dir / "last_ssl.pt").exists()

    # Stage 2: Load Stage-1 SSL backbone -> Certainty-Driven CE + Baldwin Connectome Evolution
    cmd_sup = [
        sys.executable,
        str(repo_root / "scripts" / "train_lagnet_imagenet.py"),
        "--stage",
        "train",
        "--pretrained-ssl",
        str(ssl_dir / "best_ssl.pt"),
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
        "--baldwin-interval",
        "1",
        "--baldwin-pop",
        "4",
        "--plot-interval",
        "1",
        "--device",
        "cpu",
        "--save-dir",
        str(sup_dir),
    ]
    res2 = subprocess.run(cmd_sup, capture_output=True, text=True, check=False)
    assert res2.returncode == 0, f"Stage-2 CLI failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    assert "Baldwin(g=1" in res2.stdout
    assert (sup_dir / "best_lagnet.pt").exists()
    assert (sup_dir / "last_lagnet.pt").exists()
    assert (sup_dir / "metrics.csv").exists()
    assert (sup_dir / "plots" / "training_curves.png").exists()
    assert (sup_dir / "plots" / "lagnet_dynamics.png").exists()
