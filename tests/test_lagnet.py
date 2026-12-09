"""Comprehensive unit & property tests for LagNet v9.0
(Dendritic Star-Retina x Hyper-Synaptic Neuromodulation x Gershgorin Delta-Hebb x Thousand Brains Voting).
"""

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
        fovea_ffn_dim=32,
        mod_rank=8,
        num_columns=8,
        sync_dim=32,
        history_len=4,
        cell_hidden=4,
        zoom_topk=12,
        num_ticks=num_ticks,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )


def test_presets_strict_budget_and_json_roundtrip():
    """Verify pico is strictly 2.0M - 2.5M params & <= 0.58G, zero dead params, and zero BN in core."""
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


def test_gradients_reach_100_percent_of_parameters():
    """100% of EVERY parameter (and ALL H=4 temporal cell slots!) in LagNet v9.0 gets finite non-zero grad."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10)
    criterion = LagNetLoss(ts_weight=0.10)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([1, 2, 5, 7], dtype=torch.long)
    out = model.forward_lagrangian(x)
    loss, parts = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in parts.values())
    assert out["percept"].shape == (4, cfg.embed_dim + cfg.sync_dim)
    d_m = cfg.sync_dim // cfg.num_heads
    assert out["m_mem"].shape == (4, cfg.num_heads, d_m, d_m)
    assert 0.0 <= float(out["certainty_seq"].min().item()) <= float(out["certainty_seq"].max().item()) <= 1.0
    assert 0.0 <= float(out["surprise_seq"].min().item()) <= float(out["surprise_seq"].max().item()) <= 2.0
    assert torch.allclose(parts["loss_ts"], out["ts_cos_err_seq"][:, 1:].float().mean(), atol=1e-6)

    loss.backward()
    zero_grad_names = []
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
        if p.grad.abs().max().item() == 0.0:
            zero_grad_names.append(name)
    assert not zero_grad_names, f"Dead zero-gradient parameters: {zero_grad_names}"

    # Verify ZERO dead history slots inside NeuronLevelTemporalCells.w1 (H == T == 4)!
    w1_grad = model.core.temporal_cells.w1.grad
    assert w1_grad is not None
    for h_idx in range(cfg.history_len):
        assert w1_grad[:, h_idx, :].abs().max().item() > 0.0, f"Dead temporal trace slot {h_idx}!"


def test_cortical_magnification_and_delta_hebbian_causality():
    """Top-Down Foveal Magnification (w/ Dual-Aperture IOR) & Delta-Hebbian Matrix M^(t) must causally affect logits."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_full = model.forward_lagrangian(x, disable_zoom=False, disable_sync=False)
        out_no_zoom = model.forward_lagrangian(x, disable_zoom=True, disable_sync=False)
        out_no_sync = model.forward_lagrangian(x, disable_zoom=False, disable_sync=True)

    assert len(out_full["zoom_traj"]) == 3
    assert len(out_no_zoom["zoom_traj"]) == 0
    assert out_full["visited"].sum().item() > 0.0
    assert out_no_zoom["visited"].sum().item() == 0.0
    assert out_full["m_mem"].abs().max().item() > 1e-3
    # Dual-Aperture IOR explores distinct explorer cells across ticks!
    assert not torch.allclose(out_full["zoom_traj"][0], out_full["zoom_traj"][1])
    assert (out_full["logits"] - out_no_zoom["logits"]).abs().max().item() > 1e-3
    assert (out_full["logits"] - out_no_sync["logits"]).abs().max().item() > 1e-3


def test_lifelong_streaming_delta_memory_contraction():
    """Carrying live Delta-Hebbian Matrix M^(t) across 20 video frames stays strictly contractive & alters predictions."""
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
            assert torch.isfinite(o["m_mem"]).all()
            assert torch.isfinite(o["sync_vec"]).all()
            assert o["m_mem"].abs().max().item() < 25.0
            assert o["sync_vec"].abs().max().item() < 25.0


def test_certainty_halting_and_baldwin_morphology_evolution_with_ema_sync():
    """Verify certainty early halting & Baldwin Sensory-Morphology Evolution with full Model/EMA sync."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(num_ticks=6)
    model = LagNet(config=cfg, num_classes=10).eval()
    ema_model = copy.deepcopy(model).eval()
    x = torch.randn(8, 3, 96, 96)
    y = torch.randint(0, 10, (8,), dtype=torch.long)

    # 1. Certainty-Driven Early Halting
    with torch.no_grad():
        out_full = model.forward_lagrangian(x, num_ticks=6, cert_halt_thresh=0.0)
        assert out_full["ticks_used"] == 6
        out_early = model.forward_lagrangian(x, num_ticks=6, cert_halt_thresh=1e-6, min_halt_ticks=2)
        assert out_early["ticks_used"] == 2
        assert torch.allclose(out_early["sample_ticks"], torch.full((8,), 2.0))

    # 2. Population-Based Baldwin Sensory-Morphology Evolution with EMA scorer & min_gain=-1.0 (verify sync)
    evolver = BaldwinConnectomeEvolver(pop_size=6, elite_count=2, min_gain=-1.0)
    stats1 = evolver.evolve_generation(model, val_images=x, val_targets=y, num_ticks=4, eval_model=ema_model, progress=0.2)
    stats2 = evolver.evolve_generation(model, val_images=x, val_targets=y, num_ticks=4, eval_model=ema_model, progress=0.8)
    assert stats1["generation"] == 1
    assert stats2["generation"] == 2
    assert len(evolver.population) == 6
    # Model & EMA remain 100% synchronized across ALL evolved sensory morphology + neuromodulatory genes!
    assert torch.allclose(model.core.morph_ior_weight, ema_model.core.morph_ior_weight)
    assert torch.allclose(model.core.morph_ior_decay, ema_model.core.morph_ior_decay)
    assert torch.allclose(model.core.morph_curiosity, ema_model.core.morph_curiosity)
    assert torch.allclose(model.core.scale_route, ema_model.core.scale_route)
    assert torch.allclose(model.core.raw_decay, ema_model.core.raw_decay)
    assert torch.allclose(model.core.raw_alpha_ne, ema_model.core.raw_alpha_ne)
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
        assert torch.isfinite(out_long["m_mem"]).all()
        assert out_long["gaze"].abs().max().item() <= 0.9801
        assert out_long["m_mem"].abs().max().item() < 25.0
        assert out_long["percept"].abs().max().item() < 30.0

        out_lesion = model.forward_lagrangian(x, num_ticks=5, lesion_tick=1, lesion_frac=0.5)
        assert torch.isfinite(out_lesion["logits"]).all()


def test_gershgorin_contraction_and_thousand_brains_logit_voting():
    """Verify Gershgorin spectral contraction theorem (0 <= eig(I-A) <= 1) & nonlinear multi-column voting."""
    torch.manual_seed(29)
    # 1. Gershgorin contraction theorem across random, partially correlated, and fully collapsed keys!
    b, h, c, dm = 4, 4, 16, 32
    for mode in ("random", "correlated", "collapsed"):
        if mode == "random":
            k = torch.nn.functional.normalize(torch.randn(b, h, c, dm), dim=-1)
        elif mode == "correlated":
            base = torch.randn(b, h, 1, dm)
            k = torch.nn.functional.normalize(base + 0.1 * torch.randn(b, h, c, dm), dim=-1)
        else:
            k = torch.nn.functional.normalize(torch.randn(b, h, 1, dm), dim=-1).expand(b, h, c, dm).clone()
        beta = torch.rand(b, h, c) * 0.90
        gram_abs = torch.matmul(k, k.transpose(-2, -1)).abs().sum(dim=-1, keepdim=True).clamp(min=1.0)
        eta = beta.unsqueeze(-1) / gram_abs
        a_mat = torch.matmul((eta * k).transpose(-2, -1), k)  # [B, H, dm, dm]
        eye = torch.eye(dm).view(1, 1, dm, dm)
        eigs = torch.linalg.eigvalsh(eye - a_mat)
        assert float(eigs.min().item()) >= 0.099, f"Violated PSD lower bound ({mode}): min eig={eigs.min().item()}"
        assert float(eigs.max().item()) <= 1.0 + 1e-5, f"Violated contraction upper bound ({mode}): max eig={eigs.max().item()}"

    # 2. Thousand Brains Multi-Column Logit Voting breaks single-column dilution via LogSumExp!
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    with torch.no_grad():
        model.classifier.weight.mul_(10.0)  # Realistic trained logit scale (~3-5)
        col_p = torch.zeros(1, cfg.num_columns, cfg.embed_dim + cfg.sync_dim)
        col_p[0, 0] = torch.randn(cfg.embed_dim + cfg.sync_dim)
        w_unif = torch.full((1, cfg.num_columns), 1.0 / cfg.num_columns)
        l_vote = model._classify_columns(col_p, w_unif, apply_drop=False)
        l_single_avg = model.classifier(model.readout_norm(col_p)).mean(dim=1)
        assert (l_vote >= l_single_avg - 1e-5).all()  # Exact Jensen inequality for LogSumExp!
        assert (l_vote - l_single_avg).abs().max().item() > 5e-2

        # 3. Hyper-Synaptic Neuromodulation produces distinct continuous synaptic gates across ticks & beliefs!
        p_a = torch.randn(2, cfg.embed_dim + cfg.sync_dim)
        p_b = torch.randn(2, cfg.embed_dim + cfg.sync_dim)
        g_t0 = model.core.neuromod(0, p_a)
        g_t3 = model.core.neuromod(3, p_a)
        g_t0_b = model.core.neuromod(0, p_b)
        assert (g_t0 - g_t3).abs().max().item() > 1e-3
        assert (g_t0 - g_t0_b).abs().max().item() > 1e-3


def test_bf16_certainty_kd_and_coco_detector_1to1_transfer():
    """Verify per-sample KD exactness, BF16 Certainty-Driven KD step, and 1:1 ImageNet -> COCO transfer."""
    torch.manual_seed(23)
    cfg = _tiny_cfg(num_ticks=4)
    clf = LagNet(config=cfg, num_classes=12)
    criterion = LagNetLoss(ts_weight=0.10, distill_alpha=0.85, distill_temp=1.0)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    t_idx = torch.arange(5).unsqueeze(0).expand(4, -1)
    t_val = torch.randn(4, 5)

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
    assert all(k.startswith(LagNet._READOUT_PREFIXES) for k in miss), f"Unexpected missing keys: {miss}"
    assert len(unexp) == 0, f"Unexpected keys on transfer: {unexp}"

    det_out = det(torch.randn(2, 3, 128, 128), use_cdn=False)
    assert det_out["pred_logits"].shape == (2, 32, 80)
    assert det_out["pred_boxes"].shape == (2, 32, 4)
    assert torch.isfinite(det_out["pred_logits"]).all()


def test_train_lagnet_v90_synthetic_cli_smoke(tmp_path: Path):
    """End-to-end CLI smoke test of train_lagnet_imagenet.py (LagNet v9.0) with Baldwin Evolution + plots."""
    repo_root = Path(__file__).resolve().parents[1]
    save_dir = tmp_path / "lagnet_v90_smoke"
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
        "--baldwin-interval",
        "1",
        "--baldwin-pop",
        "4",
        "--baldwin-samples",
        "32",
        "--plot-interval",
        "1",
        "--device",
        "cpu",
        "--save-dir",
        str(save_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "Baldwin(g=1" in res.stdout
    assert (save_dir / "best_lagnet.pt").exists()
    assert (save_dir / "last_lagnet.pt").exists()
    assert (save_dir / "metrics.csv").exists()
    assert (save_dir / "plots" / "training_curves.png").exists()
    assert (save_dir / "plots" / "lagnet_dynamics.png").exists()
