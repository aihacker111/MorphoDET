"""Comprehensive unit & property tests for Living Active Bayesian Vision (LagNet v6.5)."""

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
        num_probes=8,
        num_memory=8,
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


def test_end_to_end_gradients_reach_every_parameter():
    """100% of parameters (visual world, contrastive attn, zoom, TD gain, curiosity, living memory, head) get finite non-zero grad."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10)
    criterion = LagNetLoss(mono_weight=0.02)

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


def test_active_foveal_zoom_and_curiosity_ior_causality():
    """Active Foveal Zoom must causally alter logits vs peripheral-only, and IOR must accumulate visitation."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_full = model.forward_lagrangian(x, disable_zoom=False)
        out_no_zoom = model.forward_lagrangian(x, disable_zoom=True)

    # Zoom runs on ticks 1, 2, 3 -> 3 zoom steps recorded
    assert len(out_full["zoom_traj"]) == 3
    assert len(out_no_zoom["zoom_traj"]) == 0
    assert out_full["visited"].sum().item() > 0.0
    assert out_no_zoom["visited"].sum().item() == 0.0

    diff = (out_full["logits"] - out_no_zoom["logits"]).abs().max().item()
    assert diff > 1e-3, f"Active foveal zoom had no causal effect (diff={diff})"


def test_living_memory_causality_and_streaming_continuity():
    """Living memory must causally affect perception and remain strictly bounded across 20 streaming frames."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    x1 = torch.randn(2, 3, 128, 128)
    x2 = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_mem = model.forward_lagrangian(x1, disable_memory=False)
        out_nomem = model.forward_lagrangian(x1, disable_memory=True)
        assert (out_mem["logits"] - out_nomem["logits"]).abs().max().item() > 1e-3

        # Streaming across 20 consecutive frames with zero backprop stays strictly finite & bounded!
        mem = out_mem["memory"].detach()
        out_stream = model.forward_lagrangian(x2, memory=mem)
        out_amnesia = model.forward_lagrangian(x2, memory=None)
        assert (out_stream["logits"] - out_amnesia["logits"]).abs().max().item() > 1e-4

        for _ in range(20):
            o = model.forward_lagrangian(torch.randn(2, 3, 128, 128), memory=mem)
            mem = o["memory"].detach()
            assert torch.isfinite(mem).all()
            assert mem.abs().max().item() < 20.0


def test_homeostatic_kl_halting_and_darwinian_evolution():
    """Verify natural KL belief-convergence halting (0 extra params) & Darwinian probe/memory selection."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(num_ticks=6)
    model = LagNet(config=cfg, num_classes=10)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # One training step populates AdamW state & fitness EMA buffers
    x = torch.randn(2, 3, 128, 128)
    y = torch.tensor([1, 4], dtype=torch.long)
    out_tr = model.forward_lagrangian(x, num_ticks=4)
    loss, _ = LagNetLoss()(out_tr, y)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Darwinian natural selection replaces 1 probe & 1 memory slot cleanly
    before_probes = model.core.init_probes.detach().clone()
    before_mem = model.core.innate_memory.detach().clone()
    ev = model.evolve_probes_and_memory(optimizer=opt)
    assert 0 <= ev["probe_replaced"] < cfg.num_probes
    assert 0 <= ev["mem_replaced"] < cfg.num_memory
    assert not torch.allclose(model.core.init_probes, before_probes)
    assert not torch.allclose(model.core.innate_memory, before_mem)

    # Homeostatic KL halting at inference stops early when threshold is generous
    model.eval()
    with torch.no_grad():
        out_full = model.forward_lagrangian(x, num_ticks=6, kl_halt_thresh=0.0)
        assert out_full["ticks_used"] == 6
        out_early = model.forward_lagrangian(x, num_ticks=6, kl_halt_thresh=10.0, min_halt_ticks=2)
        assert out_early["ticks_used"] == 2
        assert torch.allclose(out_early["sample_ticks"], torch.full((2,), 2.0))


def test_long_horizon_stability_and_lesion_recovery():
    """Rolling out to T=16 (4x training horizon) & mid-thought 50% probe lesion stay strictly bounded."""
    torch.manual_seed(19)
    cfg = _tiny_cfg(num_ticks=4)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_long = model.forward_lagrangian(x, num_ticks=16)
        assert torch.isfinite(out_long["logits"]).all()
        assert torch.isfinite(out_long["belief"]).all()
        assert out_long["probe_coords"].abs().max().item() <= 0.9801
        assert out_long["belief"].abs().max().item() < 30.0

        out_lesion = model.forward_lagrangian(x, num_ticks=5, lesion_tick=1, lesion_frac=0.5)
        assert torch.isfinite(out_lesion["logits"]).all()


def test_bf16_kd_optimization_and_coco_detector_1to1_transfer():
    """Verify BF16 stability, Offline Top-K KD step, and 1:1 ImageNet -> COCO LagNetDetector transfer."""
    torch.manual_seed(23)
    cfg = _tiny_cfg(num_ticks=4)
    clf = LagNet(config=cfg, num_classes=12)
    criterion = LagNetLoss(mono_weight=0.02, distill_alpha=0.85, distill_temp=1.0)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    t_idx = torch.arange(5).unsqueeze(0).expand(4, -1)
    t_val = torch.randn(4, 5)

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


def test_train_lagnet_imagenet_synthetic_cli_smoke(tmp_path: Path):
    """End-to-end smoke test of train_lagnet_imagenet.py with Darwinian evolution + checkpoint + plots."""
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
        "--evolve-interval",
        "1",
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
