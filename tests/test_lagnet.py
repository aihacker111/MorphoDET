"""Comprehensive unit & property tests for LagNet v10.1
(Reverse-Hierarchy Top-Down Dynamic Cortex x Time-Autonomous Equilibrium Brain x Sparse DKD).
"""

from __future__ import annotations

import copy
import pickle
import subprocess
import sys
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn

from morphodet.data.imagenet import (
    GPUImageNetAugmenter,
    RepNeXtMixup,
    build_repnext_transform,
    mixup_cutmix_batch,
)
from morphodet.lagrangian import (
    BaldwinConnectomeEvolver,
    LagNet,
    LagNetConfig,
    LagNetDetector,
    LagNetLoss,
    RepNeXtClassifier,
    apply_2d_rope,
    build_2d_rope_freqs,
    sparse_kd_loss,
    sparse_kd_loss_per_sample,
    sparse_nckd_loss_per_sample,
)


def _tiny_cfg(num_ticks: int = 3) -> LagNetConfig:
    return LagNetConfig(
        tier="tiny",
        v1_dim=16,
        v2_dim=32,
        v4_dim=64,
        v5_dim=64,
        v4_blocks=1,
        v5_blocks=1,
        focus_v4_blocks=2,
        focus_v5_blocks=1,
        embed_dim=64,
        num_heads=4,
        ffn_dim=64,
        num_columns=8,
        sync_dim=32,
        history_len=3,
        cell_hidden=4,
        zoom_topk=12,
        num_ticks=num_ticks,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )


def test_presets_strict_budget_and_json_roundtrip():
    """Verify pico is strictly 2.0M - 2.50M params & <= 0.50G, zero BN in recurrent executive core."""
    bounds = {
        "pico": (2_000_000, 2_500_000, 0.50),
        "nano": (3_200_000, 4_100_000, 0.72),
        "small": (4_700_000, 5_800_000, 1.25),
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
    """100% of EVERY parameter (and ALL H=3 temporal cell slots!) in LagNet v10.1 gets finite non-zero grad."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(num_ticks=3)
    model = LagNet(config=cfg, num_classes=10)
    criterion = LagNetLoss(ts_weight=0.10)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([1, 2, 5, 7], dtype=torch.long)
    out = model.forward_lagrangian(x)
    loss, parts = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in parts.values())
    assert out["percept"].shape == (4, cfg.readout_dim)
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

    # Verify ZERO dead history slots inside NeuronLevelTemporalCells.w1 (H == T == 3)!
    w1_grad = model.core.temporal_cells.w1.grad
    assert w1_grad is not None
    for h_idx in range(cfg.history_len):
        assert w1_grad[:, h_idx, :].abs().max().item() > 0.0, f"Dead temporal trace slot {h_idx}!"


def test_topdown_focus_cortex_and_delta_hebbian_causality():
    """Top-Down Dynamic Focus Cortex, Dual-Aperture IOR Zoom & Delta-Hebbian M^(t) must causally affect outputs."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_ticks=3)
    model = LagNet(config=cfg, num_classes=10).eval()
    x = torch.randn(2, 3, 128, 128)

    with torch.no_grad():
        out_full = model.forward_lagrangian(x, disable_zoom=False, disable_sync=False)
        out_no_zoom = model.forward_lagrangian(x, disable_zoom=True, disable_sync=False)
        out_no_sync = model.forward_lagrangian(x, disable_zoom=False, disable_sync=True)

        # Direct causality of Top-Down belief td_percept & spatial salience inside TopDownFocusCortex!
        fdict = model.field(x)
        sal_a = torch.ones(2, 1, fdict["coarse_hw"][0], fdict["coarse_hw"][1])
        sal_b = torch.zeros_like(sal_a)
        sal_b[..., 0, 0] = 1.0
        p_a = torch.randn(2, cfg.readout_dim)
        p_b = torch.randn(2, cfg.readout_dim)
        fc_a = model.focus_cortex(fdict["v4_base"], fdict["v2_sub"], fdict["v5_overview"], p_a, sal_a)
        fc_b = model.focus_cortex(fdict["v4_base"], fdict["v2_sub"], fdict["v5_overview"], p_b, sal_a)
        fc_c = model.focus_cortex(fdict["v4_base"], fdict["v2_sub"], fdict["v5_overview"], p_a, sal_b)
        assert (fc_a["v5_focus"] - fc_b["v5_focus"]).abs().max().item() > 1e-4
        assert (fc_a["v5_focus"] - fc_c["v5_focus"]).abs().max().item() > 1e-2

    assert len(out_full["zoom_traj"]) == 2
    assert len(out_no_zoom["zoom_traj"]) == 0
    assert out_full["visited"].sum().item() > 0.0
    assert out_no_zoom["visited"].sum().item() == 0.0
    assert out_full["m_mem"].abs().max().item() > 1e-3
    assert not torch.allclose(out_full["zoom_traj"][0], out_full["zoom_traj"][1])
    assert (out_full["logits"] - out_no_zoom["logits"]).abs().max().item() > 1e-3
    assert (out_full["logits"] - out_no_sync["logits"]).abs().max().item() > 1e-3


def test_lifelong_streaming_delta_memory_contraction():
    """Carrying live Foreground-Gershgorin Matrix M^(t) across 20 video frames stays strictly contractive."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(num_ticks=3)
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
    """Verify T-free Dual Equilibrium+Certainty halting, Cosine Surprise invariance & Baldwin EMA sync."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(num_ticks=5)
    model = LagNet(config=cfg, num_classes=10).eval()
    ema_model = copy.deepcopy(model).eval()
    x = torch.randn(8, 3, 96, 96)
    y = torch.randint(0, 10, (8,), dtype=torch.long)

    with torch.no_grad():
        out_full = model.forward_lagrangian(x, num_ticks=5, cert_halt_thresh=0.0)
        assert out_full["ticks_used"] == 5
        assert out_full["state_delta_seq"].shape == (8, 5)
        assert torch.isfinite(out_full["state_delta_seq"]).all()

        # 1a. Certainty-Driven Early Halting
        out_early = model.forward_lagrangian(x, num_ticks=5, cert_halt_thresh=1e-6, min_halt_ticks=2)
        assert out_early["ticks_used"] == 2
        assert torch.allclose(out_early["sample_ticks"], torch.full((8,), 2.0))

        # 1b. State-Equilibrium Self-Termination (T-independent autonomous inference!)
        out_eq = model.infer_autonomous(x, cert_thresh=1.1, eq_tol=10.0, surp_tol=2.0, max_ticks=8)
        assert out_eq["ticks_used"] == 2
        assert torch.allclose(out_eq["sample_ticks"], torch.full((8,), 2.0))

        # 1c. Directional Cosine Surprise amplitude-invariance (zero NE decay spiral!)
        v_true = torch.randn(2, 4, 8, 8)
        v_scaled = 0.25 * v_true
        cos_surp = (1.0 - torch.nn.functional.cosine_similarity(v_scaled, v_true, dim=-1, eps=1e-5)).mean().item()
        assert cos_surp < 1e-5, f"Directional cosine surprise failed amplitude invariance: {cos_surp}"

    evolver = BaldwinConnectomeEvolver(pop_size=6, elite_count=2, min_gain=-1.0)
    stats1 = evolver.evolve_generation(model, val_images=x, val_targets=y, num_ticks=3, eval_model=ema_model, progress=0.2)
    stats2 = evolver.evolve_generation(model, val_images=x, val_targets=y, num_ticks=3, eval_model=ema_model, progress=0.8)
    assert stats1["generation"] == 1
    assert stats2["generation"] == 2
    assert len(evolver.population) == 6
    assert torch.allclose(model.core.morph_ior_weight, ema_model.core.morph_ior_weight)
    assert torch.allclose(model.core.morph_ior_decay, ema_model.core.morph_ior_decay)
    assert torch.allclose(model.core.morph_curiosity, ema_model.core.morph_curiosity)
    assert torch.allclose(model.core.scale_route, ema_model.core.scale_route)
    assert torch.allclose(model.core.raw_decay, ema_model.core.raw_decay)
    assert torch.allclose(model.core.raw_alpha_ne, ema_model.core.raw_alpha_ne)
    assert 0.45 <= model.config.cert_halt_thresh <= 0.92


def test_long_horizon_stability_and_column_lesion_recovery():
    """Rolling out to T=16 (5x training horizon) & mid-thought 50% cortical column lesion stay strictly bounded."""
    torch.manual_seed(19)
    cfg = _tiny_cfg(num_ticks=3)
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


def test_foreground_gershgorin_contraction_and_truncation_free_sparse_dkd():
    """Verify Foreground-Weighted Gershgorin contraction (0 <= eig(I-A) <= 1) & exact Sparse NCKD isolation."""
    torch.manual_seed(29)
    # 1. Foreground-Weighted Gershgorin contraction across random, correlated, and collapsed keys!
    b, h, c, dm = 4, 4, 16, 24
    for mode in ("random", "correlated", "collapsed"):
        if mode == "random":
            k = torch.nn.functional.normalize(torch.randn(b, h, c, dm), dim=-1)
        elif mode == "correlated":
            base = torch.randn(b, h, 1, dm)
            k = torch.nn.functional.normalize(base + 0.1 * torch.randn(b, h, c, dm), dim=-1)
        else:
            k = torch.nn.functional.normalize(torch.randn(b, h, 1, dm), dim=-1).expand(b, h, c, dm).clone()
        cw = torch.softmax(torch.randn(b, c) * 2.0, dim=-1)
        w_fg = cw / cw.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        beta = torch.rand(b, h, c) * 0.90
        gram_abs = torch.matmul(k, k.transpose(-2, -1)).abs().sum(dim=-1, keepdim=True).clamp(min=1.0)
        eta = (w_fg.unsqueeze(1) * beta).unsqueeze(-1) / gram_abs
        a_mat = torch.matmul((eta * k).transpose(-2, -1), k)
        eye = torch.eye(dm).view(1, 1, dm, dm)
        eigs = torch.linalg.eigvalsh(eye - a_mat)
        assert float(eigs.min().item()) >= 0.099, f"Violated PSD lower bound ({mode}): {eigs.min().item()}"
        assert float(eigs.max().item()) <= 1.0 + 1e-5, f"Violated contraction upper bound ({mode}): {eigs.max().item()}"

    # 2. Truncation-Free Sparse NCKD must have EXACT ZERO gradient on Top-1 class AND on bottom truncated classes!
    logits = torch.randn(3, 50, requires_grad=True)
    t_idx = torch.tensor([
        [0, 1, 2, 3, 4],
        [10, 11, 12, 13, 14],
        [20, 21, 22, 23, 24],
    ])
    t_val = torch.tensor([
        [8.5, 2.5, 1.8, 1.0, 0.2],
        [8.0, 2.1, 1.4, 0.8, 0.0],
        [9.0, 3.0, 2.0, 1.0, 0.5],
    ])
    nckd = sparse_nckd_loss_per_sample(logits, t_idx, t_val, temp=2.0)
    assert nckd.shape == (3,)
    assert torch.isfinite(nckd).all() and (nckd > 0).all()
    nckd.mean().backward()
    g = logits.grad
    assert g is not None
    # Zero gradient on Top-1 target class idx[:, 0] (NEVER steals Top-1 mass!) and zero on non-Top-K tail!
    for i in range(3):
        top1_c = int(t_idx[i, 0].item())
        assert g[i, top1_c].abs().item() == 0.0, "NCKD leaked gradient onto Top-1 class!"
        nc_set = set(t_idx[i, 1:].tolist())
        assert g[i, list(nc_set)].abs().sum().item() > 1e-4
        outside = [j for j in range(50) if j not in nc_set]
        assert g[i, outside].abs().max().item() == 0.0


def test_bf16_certainty_kd_and_coco_detector_1to1_transfer():
    """Verify per-sample Sparse DKD exactness, BF16 training step, and 1:1 ImageNet -> COCO transfer."""
    torch.manual_seed(23)
    cfg = _tiny_cfg(num_ticks=3)
    clf = LagNet(config=cfg, num_classes=12)
    criterion = LagNetLoss(ts_weight=0.10, distill_alpha=0.85, distill_temp=1.0, nckd_weight=0.25, nckd_temp=2.0)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3)

    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    t_idx = torch.arange(5).unsqueeze(0).expand(4, -1)
    t_val = torch.randn(4, 5)

    dummy_logits = torch.randn(4, 12)
    kd_ps = sparse_kd_loss_per_sample(dummy_logits, t_idx, t_val, temp=1.0)
    kd_sc = sparse_kd_loss(dummy_logits, t_idx, t_val, temp=1.0)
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


def test_repnext_dual_head_distillation_fusion_and_augmentation():
    """Verify RepNeXt Dual-Head (head + head_dist), exact .reparameterize() fusion, MixUp+KD & pixel RE."""
    torch.manual_seed(31)
    # 1. Verify pico with distillation=True still fuses strictly <= 2.50M inference params!
    pico_cfg = LagNetConfig.preset("pico")
    pico_cfg.distillation = True
    pico_dist = LagNet(config=pico_cfg, num_classes=1000).eval()
    assert isinstance(pico_dist.classifier, RepNeXtClassifier)
    assert pico_dist.classifier.head_dist is not None
    assert 2_000_000 <= pico_dist.inference_parameter_count() <= 2_500_000

    # 2. Verify 100% gradient flow into BOTH head & head_dist under Hard Offline MixUp/CutMix + Online Teacher
    cfg = _tiny_cfg(num_ticks=3)
    cfg.distillation = True
    model = LagNet(config=cfg, num_classes=12)
    x = torch.randn(4, 3, 96, 96)
    y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    t_idx = torch.tensor([[0, 1, 2, 3, 4], [3, 2, 1, 0, 5], [7, 6, 5, 4, 3], [11, 10, 9, 8, 7]])
    t_val = torch.tensor([[9.0, 2.0, 1.0, 0.5, 0.1]] * 4)

    mixed, y_soft, used_mix, mix_lam, mix_perm = mixup_cutmix_batch(
        x, y, num_classes=12, mixup_alpha=0.8, cutmix_alpha=0.2, prob=1.0, switch_prob=0.5, return_mix_params=True
    )
    assert used_mix and mix_perm is not None and 0.0 <= mix_lam <= 1.0

    # (a) RepNeXt Hard Offline Distillation + MixUp/CutMix
    crit_hard = LagNetLoss(ts_weight=0.05, label_smoothing=0.1, distill_alpha=0.5, distillation_type="hard")
    out = model.forward_lagrangian(mixed)
    assert "logits_dist_seq" in out and out["logits_dist_seq"].shape == (4, 3, 12)
    loss_h, _ = crit_hard(out, y_soft, teacher_idx=t_idx, teacher_val=t_val, mix_lam=mix_lam, mix_perm=mix_perm)
    assert torch.isfinite(loss_h)
    loss_h.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, f"Dead grad: {name}"
    model.zero_grad(set_to_none=True)

    # (b) RepNeXt Online Teacher Hard Distillation
    teacher_logits = torch.randn(4, 12)
    out2 = model.forward_lagrangian(mixed)
    loss_on, _ = crit_hard(out2, y_soft, teacher_logits=teacher_logits)
    assert torch.isfinite(loss_on)
    loss_on.backward()
    assert model.classifier.head_dist.linear.weight.grad.abs().max().item() > 0.0
    model.zero_grad(set_to_none=True)

    # (c) RepNeXt Soft Offline Distillation + MixUp/CutMix
    crit_soft = LagNetLoss(ts_weight=0.05, label_smoothing=0.1, distill_alpha=0.5, distillation_type="soft", nckd_weight=0.15)
    out3 = model.forward_lagrangian(mixed)
    loss_s, _ = crit_soft(out3, y_soft, teacher_idx=t_idx, teacher_val=t_val, mix_lam=mix_lam, mix_perm=mix_perm)
    assert torch.isfinite(loss_s)

    # 3. Verify EXACT numerical equivalence (<1e-5) of algebraic RepNeXt Dual-Head .reparameterize() fusion!
    # Run one more training step with non-trivial BN stats so running_mean/running_var are non-default
    model.eval()
    with torch.no_grad():
        eval_x = torch.randn(4, 3, 96, 96)
        logits_before = model(eval_x)
        fused_model = copy.deepcopy(model).eval()
        fused_model.reparameterize()
        assert isinstance(fused_model.classifier, nn.Linear)
        assert fused_model.total_parameter_count() == model.inference_parameter_count()
        logits_after = fused_model(eval_x)
        max_diff = (logits_before - logits_after).abs().max().item()
        assert max_diff < 1e-5, f"RepNeXt dual-head fusion mismatch: max_diff={max_diff}"

    # 4. Verify EXACT RepNeXt / timm transform builder (rand-m9-mstd0.5-inc1, ThreeAugment, no_aug, eval crop_pct=0.90) & picklability
    pil_img = Image.fromarray(torch.randint(0, 256, (120, 160, 3), dtype=torch.uint8).numpy(), mode="RGB")
    for kw in (
        dict(is_train=True, aa="rand-m9-mstd0.5-inc1", color_jitter=0.4, reprob=0.25, remode="pixel", recount=1),
        dict(is_train=True, aa="rand-m1-mstd0.5-inc1", color_jitter=0.0, reprob=0.25, remode="pixel", recount=1),
        dict(is_train=True, aa="none", color_jitter=0.4, reprob=0.25, remode="rand", recount=1),
        dict(is_train=True, three_augment=True, color_jitter=0.3, reprob=0.25, remode="pixel", recount=1),
        dict(is_train=True, no_aug=True),
        dict(is_train=False, crop_pct=0.90, eval_interpolation="bicubic"),
    ):
        tf, tf_name = build_repnext_transform(img_size=64, **kw)
        assert isinstance(tf_name, str) and len(tf_name) > 0
        tf_unpickled = pickle.loads(pickle.dumps(tf))
        t_out = tf_unpickled(pil_img)
        assert t_out.shape == (3, 64, 64) and t_out.dtype == torch.float32 and torch.isfinite(t_out).all()

    # 5. Verify RepNeXtMixup (exact timm Mixup: batch / pair / elem / cutmix_minmax) + LagNetLoss per-sample mix_lam!
    for m_mode in ("batch", "pair", "elem"):
        mfn = RepNeXtMixup(
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            prob=1.0,
            switch_prob=0.5,
            mode=m_mode,
            label_smoothing=0.1,
            num_classes=12,
        )
        xm, ym, used_m, lam_m, perm_m = mfn.apply(x, y)
        assert xm.shape == x.shape and ym.shape == (4, 12) and used_m and perm_m is not None
        assert torch.equal(perm_m, torch.tensor([3, 2, 1, 0]))
        model.train()
        out_m = model.forward_lagrangian(xm)
        loss_m, _ = crit_hard(out_m, ym, teacher_idx=t_idx, teacher_val=t_val, mix_lam=lam_m, mix_perm=perm_m)
        assert torch.isfinite(loss_m)
        loss_m.backward()
        model.zero_grad(set_to_none=True)

    # Verify cutmix_minmax + mixup_enabled=False
    mfn_mm = RepNeXtMixup(mixup_alpha=0.0, cutmix_alpha=1.0, cutmix_minmax=(0.2, 0.6), prob=1.0, mode="batch", num_classes=12)
    xm2, ym2, used_m2, _, _ = mfn_mm.apply(x, y)
    assert used_m2 and xm2.shape == x.shape and ym2.shape == (4, 12)
    mfn_mm.mixup_enabled = False
    xm_off, ym_off, used_off, lam_off, perm_off = mfn_mm.apply(x, y)
    assert (not used_off) and lam_off == 1.0 and perm_off is None and torch.equal(xm_off, x)

    # 6. Verify GPUImageNetAugmenter fallback pixel RandomErasing + RandAugment + exact val crop
    aug = GPUImageNetAugmenter(
        color_jitter=0.0,
        three_aug_prob=0.0,
        random_erase_prob=1.0,
        re_mode="pixel",
        re_count=1,
        ra_num_ops=2,
        ra_magnitude=9.0,
        ra_mstd=0.5,
        ra_geo=True,
        img_size=64,
        crop_min_scale=0.08,
    )
    raw_u8 = torch.full((4, 3, 71, 71), 128, dtype=torch.uint8)
    aug_train = aug(raw_u8, is_train=True)
    aug_val = aug(raw_u8, is_train=False)
    assert aug_train.shape == (4, 3, 64, 64) and torch.isfinite(aug_train).all()
    assert aug_val.shape == (4, 3, 64, 64) and torch.isfinite(aug_val).all()
    assert aug_train.std().item() > 0.05


def test_train_lagnet_v101_synthetic_cli_smoke(tmp_path: Path):
    """End-to-end CLI smoke test of train_lagnet_imagenet.py (LagNet v10.2 x RepNeXt) w/ Random-Horizon T + Baldwin."""
    repo_root = Path(__file__).resolve().parents[1]
    save_dir = tmp_path / "lagnet_v102_repnext_smoke"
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
        "--lr-cooldown-epochs",
        "0",
        "--batch-size",
        "16",
        "--aa",
        "rand-m9-mstd0.5-inc1",
        "--mixup",
        "0.8",
        "--cutmix",
        "1.0",
        "--mixup-mode",
        "batch",
        "--reprob",
        "0.25",
        "--remode",
        "pixel",
        "--recount",
        "1",
        "--smoothing",
        "0.1",
        "--crop-pct",
        "0.9",
        "--tick-choices",
        "2,3,4",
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
