"""Mathematical, biological, and systems verification suite for Active Living Cortex."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from morphodet.brain import (
    ActiveCortexDetector,
    ActiveCortexNet,
    LivingCortexConfig,
    LivingCortexLoss,
)


def _tiny_cfg(num_ticks: int = 4) -> LivingCortexConfig:
    return LivingCortexConfig(
        tier="pico",
        peripheral_size=32,
        fovea_size=24,
        cortical_grid=8,
        cortical_dim=48,
        concept_dim=96,
        cortex_kernel_size=5,
        num_osc_groups=4,
        osc_dim=4,
        mem_heads=2,
        mem_key_dim=16,
        mem_val_dim=16,
        num_ticks=num_ticks,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )


def test_presets_shapes_json_and_efficiency():
    """Verify all tier presets (pico, nano, small), JSON round-trip, and GFLOPs budgets."""
    for tier, max_params, max_gflops in [
        ("pico", 3_000_000, 1.5),
        ("nano", 7_000_000, 3.2),
        ("small", 18_000_000, 7.0),
    ]:
        cfg = LivingCortexConfig.preset(tier)
        cfg2 = LivingCortexConfig.from_json(cfg.to_json())
        assert cfg == cfg2

        net = ActiveCortexNet(config=cfg, num_classes=1000).eval()
        p = net.total_parameter_count()
        gf = net.estimate_gflops(img_size=224)
        assert p < max_params, f"{tier} params too high: {p:,d}"
        assert 0.1 < gf < max_gflops, f"{tier} GFLOPs unexpected: {gf:.3f}"

        with torch.no_grad():
            x = torch.randn(1, 3, 224, 224)
            logits = net(x)
            assert logits.shape == (1, 1000)
            assert torch.isfinite(logits).all()


def test_end_to_end_differentiability_all_organs():
    """Verify gradients flow cleanly into Retina (periph+fovea), Cortex (Basal+Apical),
    Kuramoto frequencies, Fast Memory, and differentiable Thalamus active gaze."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(num_ticks=4)
    model = ActiveCortexNet(config=cfg, num_classes=10)
    criterion = LivingCortexLoss(pc_weight=0.25, gaze_weight=0.1, crit_weight=0.05)

    x = torch.randn(2, 3, 96, 96)
    y = torch.tensor([2, 7], dtype=torch.long)

    out = model(x, return_all=True)
    loss, parts = criterion(out, y)
    assert torch.isfinite(loss)
    for k, v in parts.items():
        assert torch.isfinite(v), f"Non-finite loss part {k}: {v}"
    loss.backward()

    # Check every major brain organ receives finite non-zero gradients
    organ_checks = {
        "peripheral_retina": model.retina.periph_net[0].conv.weight.grad,
        "fovea_retina": model.retina.fovea_net[0].conv.weight.grad,
        "apical_topdown": model.cycle.cortex.topdown_film[0].weight.grad,
        "basal_lateral": model.cycle.cortex.basal_dw.weight.grad,
        "kuramoto_omega": model.cycle.kuramoto.omega_raw.grad,
        "fast_memory_k": model.cycle.memory.k_proj.weight.grad,
        "thalamus_gaze": model.cycle.thalamus.salience_conv[0].weight.grad,
        "classifier": model.classifier.weight.grad,
    }
    for name, grad in organ_checks.items():
        assert grad is not None, f"Missing gradient in {name}"
        assert torch.isfinite(grad).all(), f"Non-finite gradient in {name}"
        assert grad.abs().sum().item() > 0.0, f"Zero gradient in {name}"


def test_kuramoto_hypersphere_invariance_long_horizon():
    """Verify exact ||phi||_2 = 1 conservation on S^{d-1} even when unrolled 6x longer (T=24)."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_ticks=4)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()

    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        out = model.forward_living(x, num_ticks=24)

    phi = out["phi"]  # [B, G*D, H, W]
    b, _, h, w = phi.shape
    phi_g = phi.view(b, cfg.num_osc_groups, cfg.osc_dim, h, w)
    norms = phi_g.norm(p=2, dim=2)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), f"Max norm err: {(norms - 1).abs().max()}"
    assert (out["order_param_seq"] >= 0.0).all() and (out["order_param_seq"] <= 1.0 + 1e-5).all()
    assert (out["sync_map"] >= 0.0).all() and (out["sync_map"] <= 1.0 + 1e-5).all()
    assert torch.isfinite(out["logits_seq"]).all()


def test_zero_backprop_streaming_fast_memory_contraction():
    """Verify Tripartite Fast Memory M_t stays strictly bounded over a 40-image test-time
    stream with ZERO backprop & ZERO labels, and responds more strongly to surprise."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(num_ticks=3)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()

    mem = None
    norms = []
    with torch.no_grad():
        for i in range(40):
            img = torch.randn(1, 3, 96, 96) * (1.0 + 0.5 * (i % 3))
            out = model.forward_living(img, memory=mem)
            mem = out["memory"].detach()
            assert torch.isfinite(mem).all()
            norms.append(float(mem.norm().item()))

    assert max(norms) > 0.01, "Fast memory failed to store any episodic state!"
    assert max(norms) < 50.0, f"Fast memory exploded over streaming horizon: max norm={max(norms)}"

    # Verify three-factor Dopamine surprise sensitivity: larger surprise -> larger delta ||M_next - lam*M||
    with torch.no_grad():
        m0 = model.cycle.memory.init_memory(2, torch.device("cpu"))
        h = torch.randn(2, cfg.concept_dim)
        fv = torch.randn(2, cfg.cortical_dim)
        m_low, _ = model.cycle.memory.update(m0, h, fv, dopamine=torch.tensor([0.1, 0.1]))
        m_high, _ = model.cycle.memory.update(m0, h, fv, dopamine=torch.tensor([0.95, 0.95]))
        assert m_high.norm().item() > m_low.norm().item() * 2.0


def test_autonomous_early_halting_and_variable_ticks():
    """Verify Test-Time Compute Scaling (variable T) and autonomous certainty-based early halting."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(num_ticks=6)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 96, 96)

    with torch.no_grad():
        # Force high certainty on a known class so halting triggers early
        model.classifier.bias.fill_(-10.0)
        model.classifier.bias[0] = 15.0
        out_halt = model.forward_living(x, num_ticks=8, halt_thresh=0.80, min_halt_ticks=2)
        assert out_halt["ticks_used"] == 2
        assert out_halt["logits_seq"].shape == (2, 2, 10)

        # Disabled halting runs full T=10 ticks cleanly
        out_full = model.forward_living(x, num_ticks=10, halt_thresh=0.0)
        assert out_full["ticks_used"] == 10
        assert out_full["logits_seq"].shape == (2, 10, 10)


def test_cortical_lesion_self_healing():
    """Zero out 40% of cortical columns at tick 1 and verify healthy recovery by tick 6."""
    torch.manual_seed(99)
    cfg = _tiny_cfg(num_ticks=6)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 96, 96)

    with torch.no_grad():
        healthy = model.forward_living(x, num_ticks=6)
        lesioned = model.forward_living(x, num_ticks=6, lesion_tick=1, lesion_frac=0.40)

    assert torch.isfinite(lesioned["u"]).all()
    assert torch.isfinite(lesioned["logits"]).all()
    # Cortical field RMS energy recovers close to healthy range after 4 healing ticks
    h_rms = healthy["u"].pow(2).mean().sqrt().item()
    l_rms = lesioned["u"].pow(2).mean().sqrt().item()
    assert 0.5 * h_rms <= l_rms <= 1.5 * h_rms, f"Lesion failed to stabilize: healthy={h_rms:.3f}, healed={l_rms:.3f}"


def test_living_loss_convergence_and_kd():
    """Verify LivingCortexLoss (with offline KD) optimizes cleanly and reduces loss."""
    torch.manual_seed(123)
    cfg = _tiny_cfg(num_ticks=4)
    model = ActiveCortexNet(config=cfg, num_classes=8)
    criterion = LivingCortexLoss(pc_weight=0.2, gaze_weight=0.08, crit_weight=0.03, distill_alpha=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.randn(4, 3, 96, 96)
    y = torch.tensor([0, 2, 5, 7], dtype=torch.long)
    t_idx = torch.arange(4).unsqueeze(0).expand(4, 4)
    t_val = torch.randn(4, 4)

    losses = []
    for _ in range(6):
        opt.zero_grad()
        out = model(x, return_all=True)
        loss, _ = criterion(out, y, teacher_idx=t_idx, teacher_val=t_val)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_imagenet_to_coco_backbone_transfer_and_bf16():
    """Verify 1:1 ImageNet backbone transfer into ActiveCortexDetector + BF16 forward/backward."""
    torch.manual_seed(5)
    cfg = _tiny_cfg(num_ticks=3)
    clf = ActiveCortexNet(config=cfg, num_classes=1000)
    det = ActiveCortexDetector(config=cfg, num_classes=80)

    miss, unexp = det.brain.load_backbone_state_dict(clf.backbone_state_dict(), strict=False)
    # Only classifier/readout_norm belong to the classification head
    assert all(k.startswith(("classifier.", "readout_norm.")) for k in miss), f"Unexpected missing keys: {miss}"
    assert len(unexp) == 0, f"Unexpected keys: {unexp}"

    # Verify BF16 autocast stability on CPU (catches any BF16 norm/einsum/grid_sample dtype bugs!)
    x = torch.randn(2, 3, 96, 96)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = clf(x, return_all=True)
        loss, _ = LivingCortexLoss()(out, torch.tensor([1, 4]))
    assert torch.isfinite(loss)
    loss.backward()
    for n, p in clf.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"BF16 NaN/Inf grad in {n}"


def test_train_cortex_imagenet_synthetic_cli(tmp_path: Path):
    """End-to-end smoke test of scripts/train_cortex_imagenet.py on synthetic data."""
    save_dir = tmp_path / "run_smoke"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_cortex_imagenet.py"),
        "--dataset",
        "synthetic",
        "--tier",
        "pico",
        "--num-ticks",
        "3",
        "--img-size",
        "96",
        "--epochs",
        "2",
        "--phase1-epochs",
        "1",
        "--cooldown-epochs",
        "1",
        "--batch-size",
        "16",
        "--plot-interval",
        "2",
        "--device",
        "cpu",
        "--save-dir",
        str(save_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (save_dir / "best_cortex.pt").exists()
    assert (save_dir / "metrics.csv").exists()
    assert (save_dir / "logs.txt").exists()
    assert (save_dir / "plots" / "training_curves.png").exists()
    assert (save_dir / "plots" / "living_dynamics.png").exists()


def test_vfe_precision_collapse_impossible():
    """Verify exact Bayesian -log(Pi) barrier prevents ACh precision collapse (Pi -> 0)."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(num_ticks=2)
    col = ActiveCortexNet(config=cfg, num_classes=10).cycle.cortex.eval()

    u_prev = torch.randn(2, cfg.cortical_dim, cfg.cortical_grid, cfg.cortical_grid)
    basal = u_prev.clone()  # Tiny/zero prediction error scenario
    ctx = torch.randn(2, cfg.concept_dim)
    phi = torch.randn(2, cfg.osc_channels, cfg.cortical_grid, cfg.cortical_grid)

    with torch.no_grad():
        # Construct exact zero-error basal == u_hat so only the -log(Pi) barrier acts
        coarse_h, coarse_w = max(2, cfg.cortical_grid // 2), max(2, cfg.cortical_grid // 2)
        u_c = col.td_coarse_proj(torch.nn.functional.adaptive_avg_pool2d(col.pre_norm(u_prev), (coarse_h, coarse_w)))
        sc, sh = col.topdown_film(ctx).chunk(2, dim=-1)
        u_c = u_c * (1.0 + 0.5 * torch.tanh(sc)).view(2, -1, 1, 1) + sh.view(2, -1, 1, 1)
        u_hat = col.topdown_refine(torch.nn.functional.interpolate(u_c, size=(cfg.cortical_grid, cfg.cortical_grid), mode="bilinear", align_corners=False))

        col.ach_precision.weight.zero_()
        col.ach_precision.bias.fill_(-12.0)  # Pi -> pi_min (0.15, blind)
        _, _, _, vfe_blind, _ = col(u_prev, u_hat, ctx, phi)

        col.ach_precision.bias.fill_(+12.0)  # Pi -> pi_max (3.0, sharp)
        _, _, _, vfe_sharp, _ = col(u_prev, u_hat, ctx, phi)

    # With zero prediction error, blindness (Pi -> 0.15) incurs ~0.5*log(20) ~= 1.50 penalty!
    assert (vfe_blind >= 0.0).all() and (vfe_sharp >= 0.0).all()
    assert (vfe_blind > vfe_sharp + 1.0).all(), f"Expected VFE blindness penalty: blind={vfe_blind}, sharp={vfe_sharp}"


def test_retinotopic_fovea_preserves_internal_spatial_structure():
    """Verify exact inverse retinotopic warp preserves distinct top vs bottom features inside fovea."""
    torch.manual_seed(1)
    cfg = _tiny_cfg(num_ticks=2)
    retina = ActiveCortexNet(config=cfg, num_classes=10).retina.eval()

    # Construct image with bright red top half and dark blue bottom half
    img = torch.zeros(1, 3, 96, 96)
    img[:, 0, :48, :] = 2.0
    img[:, 2, 48:, :] = -2.0
    gaze = torch.tensor([[0.0, 0.0, 0.60]])

    with torch.no_grad():
        _, splat, _ = retina.attend_fovea(img, gaze)

    # Top rows vs bottom rows inside the foveated window must differ strongly (not a flat splat!)
    top_patch = splat[:, :, 2:4, 2:6].mean(dim=(-2, -1))
    bot_patch = splat[:, :, 4:6, 2:6].mean(dim=(-2, -1))
    diff = (top_patch - bot_patch).norm().item()
    assert diff > 0.25, f"Fovea warp lost internal spatial structure! diff={diff:.4f}"


def test_smooth_gaze_tracks_dominant_surprise_peak():
    """Verify smooth C^infty gaze policy steers cleanly toward a high-surprise region
    and respects the inner coordinate clamp [-0.82, 0.82] (no corner thrashing)."""
    torch.manual_seed(2)
    cfg = _tiny_cfg(num_ticks=2)
    thal = ActiveCortexNet(config=cfg, num_classes=10).cycle.thalamus.eval()

    g = cfg.cortical_grid
    u = torch.zeros(1, cfg.cortical_dim, g, g)
    concept = torch.zeros(1, cfg.concept_dim)
    sync_map = torch.ones(1, 1, g, g)
    ior = torch.zeros(1, 1, g, g)

    # Strong surprise peak in the bottom-right quadrant
    surprise = torch.zeros(1, 1, g, g)
    surprise[:, :, g - 2, g - 2] = 50.0

    with torch.no_grad():
        thal.w_surprise.fill_(3.0)
        next_gaze, _ = thal(u, concept, surprise, sync_map, ior)

    cx, cy = float(next_gaze[0, 0]), float(next_gaze[0, 1])
    assert cx > 0.35 and cy > 0.35, f"Gaze did not track bottom-right surprise peak: ({cx:.3f}, {cy:.3f})"
    assert abs(cx) <= 0.82 + 1e-5 and abs(cy) <= 0.82 + 1e-5


def test_single_tick_final_memory_receives_gradient():
    """Verify causal Predict -> Update -> Read order ensures even T=1 final tick reads M_1."""
    torch.manual_seed(3)
    cfg = _tiny_cfg(num_ticks=1)
    model = ActiveCortexNet(config=cfg, num_classes=10)
    x = torch.randn(2, 3, 96, 96)
    y = torch.tensor([1, 5], dtype=torch.long)

    out = model(x, num_ticks=1, return_all=True)
    loss, _ = LivingCortexLoss()(out, y)
    loss.backward()

    assert model.cycle.memory.v_proj.weight.grad is not None
    assert model.cycle.memory.v_proj.weight.grad.abs().sum().item() > 0.0
    assert model.cycle.memory.k_proj.weight.grad is not None
    assert model.cycle.memory.k_proj.weight.grad.abs().sum().item() > 0.0


def test_gpu_vectorized_rand_augment():
    """Verify GPU-vectorized RandAugment (rand-m9-mstd0.5-inc1) preserves shape, finiteness, and cool-down."""
    from morphodet.data.imagenet import GPUImageNetAugmenter

    torch.manual_seed(7)
    aug = GPUImageNetAugmenter(
        color_jitter=0.2,
        three_aug_prob=0.15,
        random_erase_prob=0.15,
        ra_num_ops=2,
        ra_magnitude=9.0,
        ra_mstd=0.5,
        ra_geo=True,
    )
    x_u8 = torch.randint(0, 256, (16, 3, 64, 64), dtype=torch.uint8)
    y_train = aug(x_u8, is_train=True)
    y_val = aug(x_u8, is_train=False)

    assert y_train.shape == (16, 3, 64, 64) and y_val.shape == (16, 3, 64, 64)
    assert torch.isfinite(y_train).all() and torch.isfinite(y_val).all()
    assert not torch.allclose(y_train, y_val), "RandAugment train output should differ from clean val!"

    # Cool-down disables all random augmentations -> matches clean val exactly
    aug.set_augment(color_jitter=0.0, three_aug_prob=0.0, random_erase_prob=0.0, ra_num_ops=0)
    y_cool = aug(x_u8, is_train=True)
    assert torch.allclose(y_cool, y_val, atol=1e-5)


def test_lyapunov_bounded_state_at_T32():
    """Verify Lyapunov-contractive damped ODE bounds u_t and h_t even unrolled to T=32 ticks
    and fovea_net contains zero BatchNorm layers (zero cross-tick running-stat drift)."""
    torch.manual_seed(17)
    cfg = _tiny_cfg(num_ticks=6)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()

    # Strictly zero BatchNorm inside recurrent fovea_net
    for m in model.retina.fovea_net.modules():
        assert not isinstance(m, torch.nn.BatchNorm2d), "fovea_net must not contain BatchNorm2d!"

    x = torch.randn(2, 3, 96, 96) * 2.0
    with torch.no_grad():
        out = model.forward_living(x, num_ticks=32)

    assert torch.isfinite(out["u"]).all() and torch.isfinite(out["h"]).all()
    assert out["u"].abs().max().item() < 15.0, f"u_32 blew up: {out['u'].abs().max().item()}"
    assert out["h"].abs().max().item() < 32.0, f"h_32 blew up: {out['h'].abs().max().item()}"



