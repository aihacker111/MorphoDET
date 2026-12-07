"""Mathematical, biological, and systems verification suite for Active Living Cortex v5."""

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
    apply_2d_rope,
    build_2d_rope_freqs,
)


def _tiny_cfg(num_ticks: int = 4) -> LivingCortexConfig:
    return LivingCortexConfig(
        tier="pico",
        v1_dim=24,
        v2_dim=48,
        cortical_dim=64,
        it_dim=96,
        cortical_grid=8,
        fovea_topk=16,
        num_hypotheses=4,
        cortex_kernel_size=5,
        it_num_heads=4,
        num_osc_groups=4,
        osc_dim=4,
        mem_heads=2,
        mem_key_dim=16,
        mem_val_dim=16,
        num_ticks=num_ticks,
        max_ticks=6,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )


def test_presets_shapes_json_and_efficiency():
    """Verify v5 tier presets (pico, nano, small), JSON round-trip, and strict fast param/GFLOPs budgets."""
    for tier, max_params, max_gflops in [
        ("pico", 2_850_000, 0.72),
        ("nano", 4_300_000, 1.15),
        ("small", 6_500_000, 1.95),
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


def test_2d_continuous_rope_exact_relative_geometry():
    """Verify 2D Continuous RoPE preserves vector norms and depends strictly on relative displacement (p_j - p_i)."""
    torch.manual_seed(0)
    b, h, n, dh = 2, 4, 12, 32
    freqs = build_2d_rope_freqs(dh)
    q = torch.randn(b, h, n, dh)
    k = torch.randn(b, h, n, dh)
    coords = torch.rand(b, n, 2) * 1.4 - 0.7
    shift = torch.tensor([[[0.23, -0.31]]])

    q_rot1 = apply_2d_rope(q, coords, freqs)
    k_rot1 = apply_2d_rope(k, coords, freqs)
    q_rot2 = apply_2d_rope(q, coords + shift, freqs)
    k_rot2 = apply_2d_rope(k, coords + shift, freqs)

    # Exact orthogonal norm preservation
    assert torch.allclose(q_rot1.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    # Exact translation-invariant relative inner products <RoPE(q_i, p_i+dp), RoPE(k_j, p_j+dp)>
    sim1 = torch.matmul(q_rot1, k_rot1.transpose(-2, -1))
    sim2 = torch.matmul(q_rot2, k_rot2.transpose(-2, -1))
    assert torch.allclose(sim1, sim2, atol=1e-4), f"Max RoPE shift error: {(sim1 - sim2).abs().max().item()}"


def test_end_to_end_differentiability_all_organs():
    """Verify finite non-zero gradients flow cleanly into every v5 System-1 & System-2 organ."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(num_ticks=4)
    model = ActiveCortexNet(config=cfg, num_classes=10)
    criterion = LivingCortexLoss(pc_weight=0.20, gaze_weight=0.10, crit_weight=0.05, metabolic_weight=0.02)

    x = torch.randn(2, 3, 96, 96)
    y = torch.tensor([2, 7], dtype=torch.long)

    out = model(x, return_all=True)
    loss, parts = criterion(out, y)
    assert torch.isfinite(loss)
    for k, v in parts.items():
        assert torch.isfinite(v), f"Non-finite loss part {k}: {v}"
    loss.backward()

    organ_checks = {
        "v1_retina": model.retina.v1_stage[0].conv.weight.grad,
        "v2_retina": model.retina.v2_stage[0].conv.weight.grad,
        "fine_detail_cache": model.retina.fine_detail_net[0].weight.grad,
        "s1_salience": model.retina.s1_salience_head[0].weight.grad,
        "s1_classifier": model.s1_classifier.weight.grad,
        "v4_basal": model.cycle.cortex.basal_dw.weight.grad,
        "nem_fourier_curve": model.cycle.debate.contours.fourier_head[-1].weight.grad,
        "nem_ring_conv": model.cycle.debate.contours.ring_dw.weight.grad,
        "nem_vertex_falsify": model.cycle.debate.contours.vertex_falsify_pred[0].weight.grad,
        "nem_vitality_gate": model.cycle.debate.contours.vitality_gate[-1].weight.grad,
        "nem_sem_force": model.cycle.debate.contours.sem_force_head[-1].weight.grad,
        "nem_alpha_ext": model.cycle.debate.contours.raw_alpha_ext.grad,
        "debate_fovea_q": model.cycle.debate.fov_q.weight.grad,
        "debate_falsify": model.cycle.debate.falsify_pred[0].weight.grad,
        "debate_joint_sdpa": model.cycle.debate.debate_qkv.weight.grad,
        "it_topdown": model.cycle.debate.td_bridge[0].weight.grad,
        "kuramoto_omega": model.cycle.kuramoto.omega_raw.grad,
        "fast_memory_k": model.cycle.memory.k_proj.weight.grad,
        "sinusoidal_time_film": model.cycle.time_film.mlp[-1].weight.grad,
        "ponder_halt_gate": model.cycle.halt_gate.net[-1].weight.grad,
        "classifier": model.classifier.weight.grad,
    }
    for name, grad in organ_checks.items():
        assert grad is not None, f"Missing gradient in {name}"
        assert torch.isfinite(grad).all(), f"Non-finite gradient in {name}"
        assert grad.abs().sum().item() > 0.0, f"Zero gradient in {name}"


def test_asymmetric_high_res_fovea_exclusivity():
    """Verify the exclusive high-frequency detail cache F_fine causally alters System 2 predictions."""
    torch.manual_seed(4)
    cfg = _tiny_cfg(num_ticks=3)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 96, 96)

    with torch.no_grad():
        out_full = model.forward_living(x, num_ticks=3, disable_fovea=False, return_hyp_logits=True)
        out_nofov = model.forward_living(x, num_ticks=3, disable_fovea=True)

    diff = (out_full["logits"] - out_nofov["logits"]).abs().mean().item()
    assert diff > 1e-3, f"Fovea detail cache had negligible effect: diff={diff:.6f}"
    assert out_full["hyp_logits_seq"].shape == (2, 3, cfg.num_hypotheses, 10)
    # Verify progressive adaptive subdivision grew vertex count across ticks: 8 -> 12 -> 16
    p_counts = [v.shape[2] for v in out_full["contour_verts_list"]]
    assert p_counts == [8, 12, 16], f"Unexpected batched contour subdivision sequence: {p_counts}"


def test_nem_contours_unbounded_subdivision_and_boundary_force():
    """Verify NEM-Contours adaptively spawns variable unbounded vertices at inference (no fixed count)
    and external physical boundary force F_ext attracts vertices uphill toward boundary ridges."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(num_ticks=4)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()
    x = torch.randn(1, 3, 96, 96)

    with torch.no_grad():
        # Strict high threshold -> smooth edges do not split -> stays at P=8
        out_coarse = model.forward_living(x, num_ticks=4, subdivide_thresh=99.0, max_verts=64)
        # Sensitive low threshold -> edges split adaptively across ticks -> grows unboundedly (8 -> 16 -> 32 -> 64!)
        out_fine = model.forward_living(x, num_ticks=4, subdivide_thresh=0.01, max_verts=64)

    p_coarse = [v.shape[2] for v in out_coarse["contour_verts_list"]]
    p_fine = [v.shape[2] for v in out_fine["contour_verts_list"]]
    assert p_coarse[-1] == 8, f"High threshold should keep coarse 8 verts, got {p_coarse}"
    assert p_fine[-1] > p_coarse[-1] * 3, f"Low threshold should spawn many dynamic verts: {p_fine}"
    assert torch.isfinite(out_fine["logits"]).all()

    # Exact physical boundary attraction check: peak at (+0.5, +0.5) must pull origin (0, 0) toward (+x, +y)
    g = 14
    lin = torch.linspace(-1.0 + 1.0 / g, 1.0 - 1.0 / g, g)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    pot = torch.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.25).view(1, 1, g, g)
    probe_pt = torch.zeros(1, 1, 1, 2)  # origin (0, 0)
    f_ext = model.retina.sample_external_force(pot, probe_pt)
    assert f_ext[0, 0, 0, 0].item() > 0.2 and f_ext[0, 0, 0, 1].item() > 0.2, f"Wrong F_ext direction: {f_ext}"


def test_kuramoto_hypersphere_invariance_long_horizon():
    """Verify exact ||phi||_2 = 1 conservation on S^{d-1} even when unrolled 6x longer (T=24)."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_ticks=4)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()

    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        out = model.forward_living(x, num_ticks=24)

    phi = out["phi"]
    b, _, h, w = phi.shape
    phi_g = phi.view(b, cfg.num_osc_groups, cfg.osc_dim, h, w)
    norms = phi_g.norm(p=2, dim=2)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), f"Max norm err: {(norms - 1).abs().max()}"
    assert (out["order_param_seq"] >= 0.0).all() and (out["order_param_seq"] <= 1.0 + 1e-5).all()
    assert (out["sync_map"] >= 0.0).all() and (out["sync_map"] <= 1.0 + 1e-5).all()
    assert torch.isfinite(out["logits_seq"]).all()


def test_zero_backprop_streaming_fast_memory_contraction():
    """Verify Tripartite Fast Memory M_t stays bounded over a 40-image zero-backprop stream."""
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

    with torch.no_grad():
        m0 = model.cycle.memory.init_memory(2, torch.device("cpu"))
        h = torch.randn(2, cfg.concept_dim)
        fv = torch.randn(2, cfg.concept_dim)
        m_low, _ = model.cycle.memory.update(m0, h, fv, dopamine=torch.tensor([0.1, 0.1]))
        m_high, _ = model.cycle.memory.update(m0, h, fv, dopamine=torch.tensor([0.95, 0.95]))
        assert m_high.norm().item() > m_low.norm().item() * 2.0


def test_pondernet_adaptive_halting_and_variable_ticks():
    """Verify exact PonderNet stopping probabilities sum to 1 and trigger genuine dynamic early halting."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(num_ticks=6)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 96, 96)

    with torch.no_grad():
        # Full run checks exact probability simplex sum(p_halt) == 1.0
        out_full = model.forward_living(x, num_ticks=10, halt_thresh=0.0)
        assert out_full["ticks_used"] == 10
        assert out_full["logits_seq"].shape == (2, 10, 10)
        p_sum = out_full["halt_probs_seq"].sum(dim=1)
        assert torch.allclose(p_sum, torch.ones_like(p_sum), atol=1e-5)
        assert (out_full["expected_ticks"] >= 1.0).all() and (out_full["expected_ticks"] <= 10.0 + 1e-4).all()

        # High halt probability triggers immediate early exit at min_halt_ticks=2
        model.cycle.halt_gate.net[-1].bias.fill_(8.0)
        out_halt = model.forward_living(x, num_ticks=8, halt_thresh=0.85, min_halt_ticks=2)
        assert out_halt["ticks_used"] == 2
        assert out_halt["logits_seq"].shape == (2, 2, 10)
        assert torch.allclose(out_halt["halt_probs_seq"].sum(dim=1), torch.ones(2), atol=1e-5)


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
    h_rms = healthy["u"].pow(2).mean().sqrt().item()
    l_rms = lesioned["u"].pow(2).mean().sqrt().item()
    assert 0.5 * h_rms <= l_rms <= 1.5 * h_rms, f"Lesion failed to stabilize: healthy={h_rms:.3f}, healed={l_rms:.3f}"


def test_living_loss_convergence_and_kd():
    """Verify v5 LivingCortexLoss (PonderNet + Metabolic + Falsification + KD) reduces loss smoothly."""
    torch.manual_seed(123)
    cfg = _tiny_cfg(num_ticks=4)
    model = ActiveCortexNet(config=cfg, num_classes=8)
    criterion = LivingCortexLoss(pc_weight=0.15, gaze_weight=0.06, crit_weight=0.03, metabolic_weight=0.01, distill_alpha=0.5)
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
    assert all(k.startswith(("classifier.", "readout_norm.", "s1_classifier.", "s1_norm.")) for k in miss), (
        f"Unexpected missing keys: {miss}"
    )
    assert len(unexp) == 0, f"Unexpected keys: {unexp}"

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
    u_hat = torch.randn_like(u_prev)
    phi = torch.randn(2, cfg.osc_channels, cfg.cortical_grid, cfg.cortical_grid)

    with torch.no_grad():
        col.ach_precision[-1].weight.zero_()
        col.ach_precision[-1].bias.fill_(-12.0)  # Pi -> pi_min (0.15, blind)
        _, _, _, vfe_blind, _ = col(u_prev, u_hat, u_hat, phi)

        col.ach_precision[-1].bias.fill_(+12.0)  # Pi -> pi_max (3.0, sharp)
        _, _, _, vfe_sharp, _ = col(u_prev, u_hat, u_hat, phi)

    assert (vfe_blind >= 0.0).all() and (vfe_sharp >= 0.0).all()
    assert (vfe_blind > vfe_sharp + 1.0).all(), f"Expected VFE blindness penalty: blind={vfe_blind}, sharp={vfe_sharp}"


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
    """Verify GPU-vectorized RandAugment preserves shape, finiteness, and cool-down."""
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

    aug.set_augment(color_jitter=0.0, three_aug_prob=0.0, random_erase_prob=0.0, ra_num_ops=0)
    y_cool = aug(x_u8, is_train=True)
    assert torch.allclose(y_cool, y_val, atol=1e-5)


def test_lyapunov_bounded_state_at_T32():
    """Verify Continuous Sinusoidal Time FiLM + Lyapunov damped ODE bound u, h, hyps even at T=32,
    and fine_detail_net contains zero BatchNorm layers."""
    torch.manual_seed(17)
    cfg = _tiny_cfg(num_ticks=6)
    model = ActiveCortexNet(config=cfg, num_classes=10).eval()

    for m in model.retina.fine_detail_net.modules():
        assert not isinstance(m, torch.nn.BatchNorm2d), "fine_detail_net must not contain BatchNorm2d!"
    for m in model.cycle.modules():
        assert not isinstance(m, torch.nn.BatchNorm2d), "cycle must not contain BatchNorm2d!"

    x = torch.randn(2, 3, 96, 96) * 2.0
    with torch.no_grad():
        out = model.forward_living(x, num_ticks=32)

    assert torch.isfinite(out["u"]).all() and torch.isfinite(out["h"]).all() and torch.isfinite(out["hyps"]).all()
    assert out["u"].abs().max().item() < 15.0, f"u_32 blew up: {out['u'].abs().max().item()}"
    assert out["h"].abs().max().item() < 32.0, f"h_32 blew up: {out['h'].abs().max().item()}"
    assert out["hyps"].abs().max().item() < 32.0, f"hyps_32 blew up: {out['hyps'].abs().max().item()}"
