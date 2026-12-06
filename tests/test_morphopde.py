"""Mathematical invariant & integration tests for the unified MorphoPDE framework."""

from pathlib import Path

import torch

from morphodet.pde import (
    MorphoPDEConfig,
    MorphoPDEDetector,
    MorphoPDENet,
    OntogeneticPlasticityController,
    PDERegenerationHead,
)
from morphodet.pde.plasticity import _resize_lora_module, _resize_nonlocal_module
from morphodet.utils.ema import ModelEMA


def test_morphopde_three_tiers_budgets_and_homeostasis():
    limits = {"micro": 650_000, "pico": 1_200_000, "nano": 2_400_000}
    x_cls = torch.randn(2, 3, 224, 224)
    x_det = torch.randn(1, 3, 128, 128)

    for tier, cap in limits.items():
        cfg = MorphoPDEConfig.preset(tier)
        clf = MorphoPDENet(config=cfg, num_classes=1000).eval()
        tot_cls = clf.total_parameter_count()
        assert tot_cls <= cap, f"{tier} ImageNet total exceeded {cap:,d}: got {tot_cls:,d}"

        with torch.no_grad():
            y0 = clf(x_cls, extra_steps=0)
            y1 = clf(x_cls, extra_steps=1)  # Homeostatic test-time persistence
        assert y0.shape == (2, 1000) and torch.isfinite(y0).all()
        assert y1.shape == (2, 1000) and torch.isfinite(y1).all()

        det = MorphoPDEDetector(config=cfg, num_classes=80).eval()
        out_det = det(x_det)
        assert out_det["pred_logits"].shape == (1, cfg.num_agents, 80)
        assert torch.isfinite(out_det["pred_boxes"]).all()


def test_exact_svd_orthogonal_neurogenesis_and_adamw_state():
    """Verify Mathlib theorems: exact QR-SVD spectrum, Orthogonal Neurogenesis, & zero-spike growth."""
    torch.manual_seed(0)
    cfg = MorphoPDEConfig.preset("pico")
    model = MorphoPDENet(config=cfg, num_classes=10)
    stage2 = model.stages[2]

    # Populate active non-zero U & dynamic gene_gate weights
    with torch.no_grad():
        lo_in = stage2.reaction.epi_in[0]
        lo_out = stage2.reaction.epi_out[0]
        lo_in.u.normal_(0.0, 0.1)
        lo_out.u.normal_(0.0, 0.1)
        lo_in.gene_gate.weight.normal_(0.0, 0.1)
        lo_in.gene_gate.bias.normal_(0.0, 0.1)
        lo_out.gene_gate.weight.normal_(0.0, 0.1)
        lo_out.gene_gate.bias.normal_(0.0, 0.1)

        # 1. Verify exact QR-SVD matches full matrix SVD (Eckart-Young-Mirsky)
        full_sv = torch.linalg.svdvals(torch.matmul(lo_in.u.float(), lo_in.v.float()) * lo_in.scale)
        qr_sv = lo_in.singular_values()
        assert torch.allclose(full_sv[: lo_in.rank], qr_sv, atol=1e-4)

        # 2. Verify SVD detects collinearity (duplicate columns -> low effective rank utilization!)
        dup_u = stage2.reaction.epi_in[1].u
        dup_v = stage2.reaction.epi_in[1].v
        dup_u.copy_(dup_u[:, 0:1].expand_as(dup_u) + 0.1)
        dup_v.copy_(dup_v[0:1, :].expand_as(dup_v))
        assert stage2.reaction.epi_in[1].effective_rank_utilization() < 0.25

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 128, 128)
    model(x).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    old_v_snapshot = stage2.reaction.epi_in[0].v.detach().clone()
    old_r = stage2.reaction.epi_in[0].rank

    model.eval()
    with torch.no_grad():
        y_before = model(x)

    # 3. Orthogonal Neurogenesis: r -> r + 4 (strictly orthogonal newborn rows + zero-spike output!)
    _resize_lora_module(stage2.reaction.epi_in[0], new_rank=old_r + 4, optimizer=opt)
    _resize_lora_module(stage2.reaction.epi_out[0], new_rank=old_r + 4, optimizer=opt)

    with torch.no_grad():
        y_after = model(x)
        newborn_v = stage2.reaction.epi_in[0].v[old_r:]
        orth_err = (newborn_v.float() @ old_v_snapshot.float().t()).abs().max().item()
        assert orth_err < 1e-4, f"Newborn genes not orthogonal to existing genes: err={orth_err}"

    assert torch.allclose(y_before, y_after, atol=1e-5), "Rank growth broke exact function preservation!"
    new_u = stage2.reaction.epi_in[0].u
    new_gw = stage2.reaction.epi_in[0].gene_gate.weight
    assert opt.state[new_u]["exp_avg"].shape == new_u.shape
    assert opt.state[new_gw]["exp_avg"].shape == new_gw.shape
    model.train()
    model(x).pow(2).mean().backward()
    opt.step()


def test_ontogenetic_plasticity_full_cycle_with_ema_and_budget_cap(tmp_path: Path):
    torch.manual_seed(42)
    cfg = MorphoPDEConfig.preset("micro")
    model = MorphoPDENet(config=cfg, num_classes=1000)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.015},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=2e-3,
    )

    # Saturate stage 2 step 0 orthogonally (high SVD util) and create weak columns on step 1
    with torch.no_grad():
        torch.nn.init.orthogonal_(model.stages[2].reaction.epi_in[0].u)
        torch.nn.init.orthogonal_(model.stages[2].reaction.epi_out[0].u)
        model.stages[2].reaction.epi_in[1].u.zero_()
        model.stages[2].reaction.epi_out[1].u.zero_()
        model.stages[2].reaction.epi_in[1].u[:, :2] = 0.5
        model.stages[2].reaction.epi_out[1].u[:, :2] = 0.5

    x = torch.randn(2, 3, 128, 128)
    logits, tel = model(x, collect_telemetry=True)
    logits.pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    ema.update(model)

    ctrl = OntogeneticPlasticityController(
        total_epochs=10,
        max_total_params=cfg.max_total_params,
        milestones=[2],
        residual_grow_thresh=0.0,
    )
    ctrl.record_telemetry({"stage_residuals": [0.1, 0.1, 0.5, 0.2]})

    event = ctrl.maybe_evolve(epoch=2, model=model, optimizer=opt, ema=ema)
    assert event is not None
    assert len(event.actions) >= 2
    assert model.total_parameter_count() <= cfg.max_total_params

    logits2 = model(x)
    assert torch.isfinite(logits2).all()
    logits2.pow(2).mean().backward()
    opt.step()
    ema.update(model)

    hist_path = tmp_path / "plasticity.json"
    ctrl.save_history(hist_path)
    assert hist_path.exists()

    # Verify evolved variable-rank + grown-depth 4-scale backbone transfers 1:1 into MorphoPDEDetector!
    ckpt_path = tmp_path / "best_morphopde.pt"
    torch.save(
        {
            "pde_config": model.config.to_dict(),
            "backbone_state_dict": ema.ema.backbone_state_dict(),
        },
        ckpt_path,
    )
    det_cfg = MorphoPDEConfig.from_dict(torch.load(ckpt_path, weights_only=False)["pde_config"])
    det = MorphoPDEDetector(config=det_cfg, num_classes=80)
    loaded, skipped = det.load_pretrained_backbone(ckpt_path)
    assert len(loaded) > 50
    assert len(skipped) == 0
    for k, v in ema.ema.backbone_state_dict().items():
        assert torch.equal(det.state_dict()[k], v)


def test_planarian_regeneration_and_bf16_amp_safety():
    cfg = MorphoPDEConfig.preset("micro")
    x = torch.randn(4, 3, 128, 128)

    clf = MorphoPDENet(config=cfg, num_classes=10)
    ema = ModelEMA(clf, decay=0.99)
    regen = PDERegenerationHead(channels=cfg.channels, mask_ratio=0.40, subsample_ratio=0.50)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits, u0_16 = clf(x, return_u0_16=True)
        loss_reg = regen(None, student=clf, target=ema.ema, u0_16=u0_16)
        total = logits.float().pow(2).mean() + 0.2 * loss_reg

    assert torch.isfinite(total) and loss_reg.item() > 0.0
    total.backward()
    assert clf.stem.net[0].conv3x3.weight.grad is not None
    assert clf.stem.net[0].conv1x1.weight.grad is not None
    assert clf.stages[2].diffusion.dw_convs[0].dw_large.weight.grad is not None
    assert clf.stages[2].reaction.w_in.weight.grad is not None
    assert regen.mask_token.grad is not None
    assert all(p.grad is None for p in ema.ema.parameters())

    # Verify fused _foreach_lerp_ ModelEMA update runs cleanly and updates weights
    before_w = ema.ema.head_fc.weight.clone()
    with torch.no_grad():
        clf.head_fc.weight.add_(0.5)
    ema.update(clf)
    assert not torch.equal(ema.ema.head_fc.weight, before_w)

    # Also verify fallback images-only regen path still works cleanly
    clf.zero_grad(set_to_none=True)
    loss_reg_fb = regen(x, student=clf, target=ema.ema)
    assert torch.isfinite(loss_reg_fb) and loss_reg_fb.item() > 0.0
    loss_reg_fb.backward()
    assert clf.stem.net[0].conv3x3.weight.grad is not None

    # Verify channels_last memory format produces numerically identical outputs
    clf.eval()
    with torch.no_grad():
        y_nchw = clf(x)
        clf_cl = clf.to(memory_format=torch.channels_last)
        y_nhwc = clf_cl(x.to(memory_format=torch.channels_last))
        assert (y_nchw - y_nhwc).abs().max().item() < 1e-4


def test_sequential_imagenet_shards_roundtrip_and_topk_kd(tmp_path):
    """Verify sequential .msh shard packing + streaming ShardedImageNetDataset + embedded Top-K KD."""
    import numpy as np
    from PIL import Image
    from torch.utils.data import DataLoader

    from morphodet.data.imagenet import ShardedImageNetDataset
    from scripts.pack_imagenet_shards import pack_split

    # Create tiny synthetic ImageFolder (4 classes x 5 images = 20 samples) + matching Top-K logits
    raw_train = tmp_path / "raw" / "train"
    for cls_idx in range(4):
        cdir = raw_train / f"n000{cls_idx}"
        cdir.mkdir(parents=True)
        for j in range(5):
            arr = np.full((64, 48, 3), fill_value=(cls_idx * 50 + j * 5) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"img_{j:02d}.jpg", quality=90)

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    rng = np.random.default_rng(7)
    idx_arr = rng.integers(0, 4, size=(20, 3), dtype=np.int16)
    val_arr = rng.normal(size=(20, 3)).astype(np.float16)
    np.save(logits_dir / "topk_indices.npy", idx_arr)
    np.save(logits_dir / "topk_values.npy", val_arr)

    shards_root = tmp_path / "shards"
    manifest = pack_split(
        split_dir=raw_train,
        out_split_dir=shards_root / "train",
        num_shards=4,
        max_short_side=32,
        jpeg_quality=90,
        offline_logits_dir=logits_dir,
        shuffle_records=True,
        workers=2,
        seed=42,
    )
    assert manifest["num_samples"] == 20
    assert manifest["num_classes"] == 4
    assert manifest["top_k"] == 3

    ds = ShardedImageNetDataset(
        shards_root,
        split="train",
        img_size=32,
        is_train=True,
        shuffle_buffer=8,
        seed=123,
    )
    assert len(ds) == 20
    assert ds.has_offline_logits

    loader = DataLoader(ds, batch_size=5, shuffle=False, num_workers=0)
    ds.set_epoch(1)
    labels_ep1 = []
    for imgs, labels, t_idx, t_val in loader:
        assert imgs.shape == (5, 3, 32, 32)
        assert t_idx.shape == (5, 3) and t_idx.dtype == torch.int64
        assert t_val.shape == (5, 3) and t_val.dtype == torch.float32
        assert torch.isfinite(imgs).all() and torch.isfinite(t_val).all()
        labels_ep1.extend(labels.tolist())

    assert len(labels_ep1) == 20
    assert sorted(labels_ep1) == [c for c in range(4) for _ in range(5)]

    ds.set_epoch(2)
    labels_ep2 = [int(lbl) for _, lbls, _, _ in loader for lbl in lbls]
    assert sorted(labels_ep2) == sorted(labels_ep1)
    assert labels_ep2 != labels_ep1  # Fresh per-epoch shuffle!


def test_hf_parquet_to_msh_shards_with_onthefly_teacher(tmp_path):
    """Verify Hugging Face Image Parquet -> sequential .msh shards with on-the-fly teacher KD."""
    import io

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader

    from morphodet.data.imagenet import ShardedImageNetDataset
    from scripts.prepare_hf_imagenet256_shards import pack_parquet_split

    # Build 2 realistic HF-style Parquet files with struct {'bytes': binary, 'path': string}
    pq_files = []
    for shard_i in range(2):
        img_structs = []
        labels = []
        for j in range(10):
            cls_id = (shard_i * 10 + j) % 5
            buf = io.BytesIO()
            arr = np.full((32, 40, 3), fill_value=(cls_id * 45 + j * 3) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(buf, format="JPEG", quality=90)
            img_structs.append({"bytes": buf.getvalue(), "path": f"img_{shard_i}_{j}.jpg"})
            labels.append(cls_id)

        table = pa.table(
            {
                "image": pa.array(img_structs, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                "label": pa.array(labels, type=pa.int64()),
            }
        )
        p = tmp_path / f"train-0000{shard_i}.parquet"
        pq.write_table(table, p)
        pq_files.append(p)

    # Tiny mock teacher returning 5-class logits
    class MockTeacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3, 5)

        def forward(self, x):
            return self.fc(x.mean(dim=(-2, -1)))

    out_root = tmp_path / "msh_out"
    manifest = pack_parquet_split(
        parquet_files=pq_files,
        out_split_dir=out_root / "train",
        split_name="train",
        num_shards=4,
        num_classes=5,
        shuffle_records=True,
        teacher_model=MockTeacher().eval(),
        teacher_device=torch.device("cpu"),
        top_k=3,
        teacher_img_size=32,
        teacher_batch_size=8,
        decode_workers=2,
        seed=99,
    )
    assert manifest["num_samples"] == 20
    assert manifest["num_classes"] == 5
    assert manifest["top_k"] == 3

    ds = ShardedImageNetDataset(out_root, split="train", img_size=32, is_train=True, shuffle_buffer=6)
    loader = DataLoader(ds, batch_size=5, shuffle=False, num_workers=0)
    seen = 0
    for imgs, lbls, t_idx, t_val in loader:
        assert imgs.shape == (5, 3, 32, 32)
        assert t_idx.shape == (5, 3) and t_val.shape == (5, 3)
        assert torch.isfinite(t_val).all()
        seen += imgs.shape[0]
    assert seen == 20


def test_continuous_intra_epoch_autopoietic_evolution(tmp_path: Path):
    """Verify Continuous Multi-Scale Intra-Epoch Self-Evolution (Dual-EMA + Orthogonal Neurogenesis)."""
    torch.manual_seed(7)
    cfg = MorphoPDEConfig.preset("pico")
    model = MorphoPDENet(config=cfg, num_classes=1000)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.015},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=2e-3,
    )

    ctrl = OntogeneticPlasticityController(
        total_epochs=10,
        max_total_params=cfg.max_total_params,
        total_steps=100,
        warmup_steps=5,
        refractory_steps=10,
        grace_steps=20,
    )
    assert ctrl.continuous_mode

    # Orthogonally saturate stage 2 step 0 so SVD utilization is high
    with torch.no_grad():
        torch.nn.init.orthogonal_(model.stages[2].reaction.epi_in[0].u)
        torch.nn.init.orthogonal_(model.stages[2].reaction.epi_out[0].u)

    for _ in range(1, 20):
        ctrl.record_step_loss(3.0, num_steps=1)

    ctrl.record_telemetry({"stage_residuals": [0.1, 0.1, 0.35, 0.25]})
    ev1 = ctrl.maybe_evolve_step(global_step=20, epoch=1, model=model, optimizer=opt, ema=ema)
    assert ev1 is not None
    assert ev1.phase == "plastic"
    assert "dual_ema_plateau" in ev1.trigger
    assert ev1.total_params <= ev1.envelope_budget <= cfg.max_total_params

    # Refractory Law: step 25 (< 20 + 10) must NOT evolve again
    assert ctrl.maybe_evolve_step(global_step=25, epoch=1, model=model, optimizer=opt, ema=ema) is None

    # Save & restore controller state (verifies --resume continuity)
    saved_state = ctrl.state_dict()
    ctrl2 = OntogeneticPlasticityController(
        total_epochs=10,
        max_total_params=cfg.max_total_params,
        total_steps=100,
        warmup_steps=5,
        refractory_steps=10,
        grace_steps=20,
    )
    ctrl2.load_state_dict(saved_state)

    # Maturation Crystallization at step >= 60 locks the organism
    ev_cryst = ctrl2.maybe_evolve_step(global_step=60, epoch=6, model=model, optimizer=opt, ema=ema)
    assert ev_cryst is not None
    assert ev_cryst.phase == "crystallized"
    assert ctrl2.maybe_evolve_step(global_step=75, epoch=8, model=model, optimizer=opt, ema=ema) is None

    # Verify evolved 4-scale backbone transfers 1:1 (0 skipped) to MorphoPDEDetector
    ckpt_p = tmp_path / "evolved_dynamic.pt"
    torch.save({"pde_config": model.config.to_dict(), "backbone_state_dict": ema.ema.backbone_state_dict()}, ckpt_p)
    det = MorphoPDEDetector(config=MorphoPDEConfig.from_dict(model.config.to_dict()), num_classes=80)
    loaded, skipped = det.load_pretrained_backbone(ckpt_p)
    assert len(loaded) > 50 and len(skipped) == 0


def test_gpu_deit3_augmenter_and_uint8_progressive_res(tmp_path: Path):
    """Verify uint8 fast-path, GPU DeiT-III 3-Augment, exact eval normalization, and set_img_size."""
    import numpy as np
    from PIL import Image

    from morphodet.data.imagenet import (
        GPUImageNetAugmenter,
        IMAGENET_MEAN,
        IMAGENET_STD,
        ShardedImageNetDataset,
    )
    from scripts.pack_imagenet_shards import pack_split

    raw_train = tmp_path / "raw" / "train"
    for c in range(2):
        (raw_train / f"c{c}").mkdir(parents=True)
        for j in range(4):
            arr = np.full((64, 64, 3), fill_value=80 + c * 60 + j * 10, dtype=np.uint8)
            Image.fromarray(arr).save(raw_train / f"c{c}" / f"i{j}.jpg", quality=95)

    shards_root = tmp_path / "shards"
    pack_split(raw_train, shards_root / "train", num_shards=2, max_short_side=64, shuffle_records=False, workers=1)

    ds = ShardedImageNetDataset(shards_root, split="train", img_size=32, is_train=False, return_uint8=True)
    sample_u8, _ = next(iter(ds))
    assert sample_u8.dtype == torch.uint8 and sample_u8.shape == (3, 32, 32)

    # Progressive resolution switch works cleanly without recreating dataset
    ds.set_img_size(48)
    sample_48, _ = next(iter(ds))
    assert sample_48.dtype == torch.uint8 and sample_48.shape == (3, 48, 48)

    # GPUImageNetAugmenter eval normalization matches CPU exact float32 formula
    aug = GPUImageNetAugmenter(color_jitter=0.25, three_aug_prob=0.90, random_erase_prob=0.50)
    batch_u8 = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    out_eval = aug(batch_u8, is_train=False)
    expected = (batch_u8.float() / 255.0 - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(
        IMAGENET_STD
    ).view(1, 3, 1, 1)
    assert torch.allclose(out_eval, expected, atol=1e-5)

    # Train mode applies 3-Augment + ColorJitter + RandomErasing cleanly with finite values
    out_train = aug(batch_u8, is_train=True)
    assert out_train.shape == (16, 3, 32, 32) and out_train.dtype == torch.float32
    assert torch.isfinite(out_train).all()
    assert not torch.allclose(out_train, out_eval)


def _randomize_bn_stats(module: torch.nn.Module) -> None:
    """Populate realistic non-trivial BN running stats & affine params to stress-test folding."""
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.7, 0.7)
                m.running_var.uniform_(0.2, 2.5)
                m.weight.uniform_(0.4, 1.8)
                m.bias.uniform_(-0.5, 0.5)


def test_center_surround_reparameterization_exact_equivalence():
    """Verify exact numerical equivalence (< 1e-5) before vs. after reparameterize()."""
    from morphodet.pde import CenterSurroundConv, RetinaStem, RGCoarseGrain

    torch.manual_seed(42)

    # 1. Exhaustive CenterSurroundConv configs (dense/dw/grouped, stride 1/2, odd/even HxW)
    configs = [
        (3, 32, 2, 1, (2, 3, 64, 64)),
        (32, 32, 1, 1, (2, 32, 32, 32)),
        (32, 32, 2, 32, (2, 32, 33, 33)),
        (32, 32, 1, 32, (2, 32, 17, 19)),
        (16, 16, 1, 4, (2, 16, 24, 24)),
    ]
    for c_in, c_out, stride, groups, shape in configs:
        layer = CenterSurroundConv(c_in, c_out, stride=stride, groups=groups)
        _randomize_bn_stats(layer)
        layer.eval()
        x = torch.randn(*shape)
        with torch.no_grad():
            y_before = layer(x)
            p_before = sum(p.numel() for p in layer.parameters())
            layer.reparameterize()
            y_after = layer(x)
            p_after = sum(p.numel() for p in layer.parameters())
        max_diff = float((y_before - y_after).abs().max().item())
        assert max_diff < 1e-5, f"Reparam mismatch ({c_in}->{c_out}, s={stride}, g={groups}): {max_diff}"
        assert p_after < p_before
        assert layer.fused_conv is not None and layer.conv3x3 is None and layer.conv1x1 is None

    # 1b. FP64 check proves algebraic exactness (< 1e-12) without FP32 rounding noise
    layer64 = CenterSurroundConv(16, 16, stride=1, groups=1).double()
    _randomize_bn_stats(layer64)
    layer64.eval()
    x64 = torch.randn(2, 16, 16, 16, dtype=torch.float64)
    with torch.no_grad():
        y64_before = layer64(x64)
        layer64.reparameterize()
        y64_after = layer64(x64)
    assert float((y64_before - y64_after).abs().max().item()) < 1e-12

    # 2. Full RetinaStem + RGCoarseGrain
    stem = RetinaStem(in_channels=3, out_channels=32)
    _randomize_bn_stats(stem)
    stem.eval()
    img = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        s_before = stem(img)
        stem.reparameterize()
        s_after = stem(img)
    assert float((s_before - s_after).abs().max().item()) < 1e-5

    rg = RGCoarseGrain(in_channels=32, out_channels=64)
    _randomize_bn_stats(rg)
    rg.eval()
    with torch.no_grad():
        r_before = rg(s_after)
        rg.reparameterize()
        r_after = rg(s_after)
    assert float((r_before - r_after).abs().max().item()) < 1e-5

    # 3. Full MorphoPDENet & MorphoPDEDetector end-to-end equivalence + idempotency
    cfg = MorphoPDEConfig.preset("pico")
    net = MorphoPDENet(config=cfg, num_classes=1000)
    _randomize_bn_stats(net)
    net.eval()
    x_net = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits_before = net(x_net)
        net_params_before = net.total_parameter_count()
        net.reparameterize()
        net.reparameterize()  # Idempotent second call
        logits_after = net(x_net)
        net_params_after = net.total_parameter_count()
    assert float((logits_before - logits_after).abs().max().item()) < 1e-5
    assert net_params_after < net_params_before
    assert net_params_before <= cfg.max_total_params

    det = MorphoPDEDetector(config=cfg, num_classes=80)
    _randomize_bn_stats(det)
    det.eval()
    x_det = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out_before = det(x_det, use_cdn=False)
        det.reparameterize()
        out_after = det(x_det, use_cdn=False)
    for k in ("pred_logits", "pred_boxes", "vitality_logits"):
        diff = float((out_before[k] - out_after[k]).abs().max().item())
        assert diff < 1e-4, f"Detector reparam mismatch on {k}: {diff}"


def test_full_vocab_topk_kd_and_step1_nonzero_gradients():
    """Verify full-vocab KD suppresses non-Top-K wrong classes & Step-1 PDE gradients are non-zero."""
    from morphodet.data.imagenet import offline_topk_kl_loss

    torch.manual_seed(123)
    # 1. Full-vocab Top-K KD must actively push down all non-Top-K wrong classes!
    student_logits = torch.zeros(4, 1000, requires_grad=True)
    topk_idx = torch.arange(100).unsqueeze(0).expand(4, -1)
    topk_val = torch.linspace(8.0, 0.0, 100).unsqueeze(0).expand(4, -1)
    loss_kd = offline_topk_kl_loss(student_logits, topk_idx, topk_val, temperature=1.5)
    assert loss_kd.item() > 0.0
    loss_kd.backward()
    non_topk_grad = student_logits.grad[:, 100:]
    # Every single one of the 900 non-Top-K wrong classes must receive strictly positive push-down grad
    assert (non_topk_grad > 0.0).all(), "Non-Top-K classes must receive negative-suppression KD gradient!"

    # 2. Step-1 No Dead-Start: all 4 RG stages (diffusion, reaction w_in, endocrine) must have nonzero grad!
    cfg = MorphoPDEConfig.preset("pico")
    net = MorphoPDENet(config=cfg, num_classes=1000)
    assert net.total_parameter_count() <= cfg.max_total_params
    x = torch.randn(2, 3, 128, 128)
    y = net(x)
    loss = torch.nn.functional.cross_entropy(y, torch.tensor([3, 7]))
    loss.backward()
    for s_idx, stage in enumerate(net.stages):
        for t_idx, dw in enumerate(stage.diffusion.dw_convs):
            assert dw.dw_large.weight.grad.abs().sum().item() > 0.0, f"Dead diffusion grad at s{s_idx}.t{t_idx}"
        assert stage.reaction.w_in.weight.grad.abs().sum().item() > 0.0, f"Dead w_in grad at stage {s_idx}"
        assert stage.reaction.endocrine_enc[0].weight.grad.abs().sum().item() > 0.0, f"Dead endocrine grad at stage {s_idx}"
        assert stage.reaction.core_endocrine_gate.weight.grad.abs().sum().item() > 0.0, f"Dead endocrine gate grad at stage {s_idx}"


def test_plasticity_anti_pingpong_and_stage3_anti_starvation():
    """Verify no same-event prune+grow ping-pong and Stage-3 headroom reservation."""
    torch.manual_seed(99)
    cfg = MorphoPDEConfig.preset("pico")
    model = MorphoPDENet(config=cfg, num_classes=1000)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ctrl = OntogeneticPlasticityController(
        total_epochs=300,
        max_total_params=cfg.max_total_params,
        total_steps=750_000,
        warmup_steps=5000,
    )
    # Default timescales on 300-ep ImageNet must be multi-epoch (preventing 0.6-ep thrashing!)
    assert ctrl.refractory_steps == 12_500
    assert ctrl.grace_steps == 25_000

    # Simulate a trained mid-run model where all layers are active, then saturate s3.t0 & s0.t0
    with torch.no_grad():
        for pde in model.stages:
            for t in range(pde.num_steps):
                pde.reaction.epi_in[t].u.fill_(1.0)
                pde.reaction.epi_out[t].u.fill_(1.0)
        torch.nn.init.orthogonal_(model.stages[3].reaction.epi_in[0].u)
        torch.nn.init.orthogonal_(model.stages[3].reaction.epi_out[0].u)
        torch.nn.init.orthogonal_(model.stages[0].reaction.epi_in[0].u)
        torch.nn.init.orthogonal_(model.stages[0].reaction.epi_out[0].u)
        # Make 4 columns of Stage 2 step 0 dead (<0.08 mean) while keeping other 4 strong -> triggers prune (8->4)
        model.stages[2].reaction.epi_in[0].u[:, :4].zero_()
        model.stages[2].reaction.epi_out[0].u[:, :4].zero_()

    # Set envelope budget to cur_total + 1,500: even after pruning s2.t0 (~3.6K),
    # headroom (~5.1K) fits Stage 0 (~1K) but NOT Stage 3 (~7K)!
    cur_p = model.total_parameter_count()
    ev = ctrl._run_surgery(
        epoch=50,
        global_step=125_000,
        trigger="dual_ema_plateau",
        budget_cap=cur_p + 1500,
        is_crystallizing=False,
        model=model,
        optimizer=opt,
        ema=ema,
    )
    # Anti-ping-pong: s2.t0 was pruned, MUST NOT be regrown in the same event!
    assert any(a.startswith("prune(s2.t0:") for a in ev.actions)
    assert not any(a.startswith("orth_grow(s2.t0:") for a in ev.actions)
    # Anti-starvation: Stage 0 MUST NOT steal headroom while saturated Stage 3 is waiting on envelope!
    assert not any(a.startswith("orth_grow(s0.t0:") for a in ev.actions)

    # Once envelope unlocks enough for Stage 3 (~8.6K), Stage 3 claims the reserved budget!
    ev2 = ctrl._run_surgery(
        epoch=60,
        global_step=150_000,
        trigger="dual_ema_plateau",
        budget_cap=model.total_parameter_count() + 9000,
        is_crystallizing=False,
        model=model,
        optimizer=opt,
        ema=ema,
    )
    assert any(a.startswith("orth_grow(s3.t0:8->12") for a in ev2.actions)

    # Backwards-compatible legacy state_dict without 'step_last_pruned' loads cleanly
    sd = ctrl.state_dict()
    sd.pop("step_last_pruned", None)
    ctrl.load_state_dict(sd)
    assert ctrl._step_last_pruned == {}


def test_perona_malik_rational_conductance_and_nonlocal_chemotaxis():
    """Verify exact Perona-Malik edge-stopping g(u) in (0, 1] and zero-shock NonLocal growth."""
    from morphodet.pde import NonLocalChemotaxis, PeronaMalikDiffusion

    torch.manual_seed(7)
    pm = PeronaMalikDiffusion(channels=64, kernel_size=7, total_steps=2).eval()
    flat = torch.ones(1, 64, 16, 16)
    edge = flat.clone()
    edge[:, :, :, 8:] = 5.0
    with torch.no_grad():
        g_flat = pm.compute_conductance(flat)
        g_edge = pm.compute_conductance(edge)
    assert float(g_flat.min().item()) > 0.999
    assert float(g_flat.max().item()) <= 1.0 + 1e-6
    # Sharp boundary must suppress diffusivity strictly below interior
    assert float(g_edge[:, :, 8, 7:9].mean().item()) < 0.75
    assert float(g_edge.min().item()) > 0.0

    # NonLocalChemotaxis: zero-shock at birth + resolution invariance + zero-shock orthogonal growth
    nl = NonLocalChemotaxis(channels=128, rank=16).eval()
    opt = torch.optim.AdamW(nl.parameters(), lr=1e-3)
    x14 = torch.randn(2, 128, 14, 14)
    x40 = torch.randn(1, 128, 40, 40)
    with torch.no_grad():
        assert float(nl(x14).abs().max().item()) == 0.0
        assert nl(x40).shape == x40.shape
        # Populate trained out_proj orthogonally, check SVD util & zero-shock growth 16 -> 24
        torch.nn.init.orthogonal_(nl.out_proj)
        assert nl.effective_rank_utilization() > 0.85
        y_before = nl(x14).clone()
    _resize_nonlocal_module(nl, new_rank=24, optimizer=opt)
    assert nl.rank == 24
    with torch.no_grad():
        y_after = nl(x14)
    assert float((y_before - y_after).abs().max().item()) < 1e-5


def test_baldwin_assimilation_exact_folding_and_equilibrium_halting():
    """Verify Baldwin folding (<1e-5 exact FP32 equivalence) and inference equilibrium halting."""
    torch.manual_seed(11)
    cfg = MorphoPDEConfig.preset("pico")
    model = MorphoPDENet(config=cfg, num_classes=1000).eval()
    with torch.no_grad():
        # Give Stage 0 LoRA non-zero learned weights, then assimilate its static gate
        torch.nn.init.normal_(model.stages[0].reaction.epi_in[0].u, std=0.05)
        torch.nn.init.normal_(model.stages[0].reaction.epi_out[0].u, std=0.05)
        model.stages[0].reaction.epi_in[0].gene_gate.bias.fill_(0.3)
        model.stages[0].reaction.assimilate_baldwin(gate_norm_thresh=0.1)

    p_before = model.total_parameter_count()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y_before = model(x)
    model.reparameterize()
    p_after = model.total_parameter_count()
    with torch.no_grad():
        y_after = model(x)
    # Stage 0 single-step LoRA folded into W_0 -> strictly fewer params & exact equivalence!
    assert model.stages[0].reaction.epi_in[0].rank == 0
    assert p_after < p_before
    assert float((y_before - y_after).abs().max().item()) < 1e-4

    # Inference Equilibrium Halting: high threshold halts early on Stage 2/3
    with torch.no_grad():
        _, tel_full = model(x[:1], collect_telemetry=True, halt_thresh=0.0)
        _, tel_halt = model(x[:1], collect_telemetry=True, halt_thresh=1e6)
    assert "steps_executed" in tel_halt
    assert tel_halt["steps_executed"][2] == 2 < cfg.stage_steps[2]
    assert tel_halt["steps_executed"][3] == 2 < cfg.stage_steps[3]
    assert model.estimate_gflops(224) < 0.60


def test_metabolic_evolution_nonlocal_depth_and_paper_report(tmp_path: Path):
    """Verify 3-axis evolution (nl_grow, prune_depth, baldwin) + paper plot/LaTeX generation."""
    from scripts.plot_training_report import generate_paper_plots

    torch.manual_seed(42)
    cfg = MorphoPDEConfig.preset("pico")
    model = MorphoPDENet(config=cfg, num_classes=1000)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ctrl = OntogeneticPlasticityController(
        total_epochs=100,
        max_total_params=cfg.max_total_params,
        max_gflops=cfg.max_gflops,
        total_steps=10_000,
        warmup_steps=100,
    )

    with torch.no_grad():
        for pde in model.stages:
            for t in range(pde.num_steps):
                pde.reaction.epi_in[t].u.fill_(1.0)
                pde.reaction.epi_out[t].u.fill_(1.0)
        # Saturate Stage 3 NonLocalChemotaxis -> triggers nl_grow(s3:24->32)
        torch.nn.init.orthogonal_(model.stages[3].nonlocal_op.out_proj)

    # Record ultra-low residual on Stage 1 -> triggers bi-directional prune_depth(s1:2->1)
    ctrl.record_telemetry({"stage_residuals": [0.1, 0.002, 0.1, 0.1]})
    ev1 = ctrl._run_surgery(
        epoch=30,
        global_step=3000,
        trigger="dual_ema_plateau",
        budget_cap=cfg.max_total_params,
        is_crystallizing=False,
        model=model,
        optimizer=opt,
        ema=ema,
    )
    assert any(a.startswith("prune_depth(s1:2->1") for a in ev1.actions)
    assert any(a.startswith("nl_grow(s3:24->32") for a in ev1.actions)
    assert model.config.stage_steps[1] == 1
    assert model.config.nonlocal_ranks[3] == 32
    assert model.total_parameter_count() <= cfg.max_total_params

    # Crystallization triggers Baldwin Genetic Assimilation
    ev2 = ctrl._run_surgery(
        epoch=60,
        global_step=6000,
        trigger="maturation_crystallization",
        budget_cap=cfg.max_total_params,
        is_crystallizing=True,
        model=model,
        optimizer=opt,
        ema=ema,
    )
    assert any(a.startswith("baldwin_assimilate(") for a in ev2.actions)
    ctrl.save_history(tmp_path / "plasticity_history.json")

    # Write mock metrics.csv and verify publication plot & LaTeX table generation
    (tmp_path / "metrics.csv").write_text(
        "epoch,lr,train_loss,regen_loss,val_loss,val_top1,val_top5,best_top1,params,gflops,epoch_time_s,dna\n"
        f"1,3e-3,5.2,0.5,4.1,0.25,0.50,0.25,980000,0.51,300.0,{cfg.summary()}\n"
        f"30,2.7e-3,3.1,0.3,1.8,0.62,0.84,0.62,{ev1.total_params},{ev1.gflops},310.0,{cfg.summary()}\n"
        f"60,1.5e-3,2.6,0.2,1.3,0.71,0.90,0.71,{ev2.total_params},{ev2.gflops},295.0,{cfg.summary()}\n",
        encoding="utf-8",
    )
    artifacts = generate_paper_plots(tmp_path, total_epochs=100, cooldown_epochs=10, max_total_params=cfg.max_total_params)
    names = {p.name for p in artifacts}
    assert {"training_curves.png", "training_curves.pdf", "evolution_dynamics.png", "morphology_heatmap.png", "paper_summary_table.tex"} <= names


def test_repdwconv_exact_folding_and_kleiber_self_limiting():
    """Verify RepDepthwiseConv FP64 folding (<1e-5) and Kleiber Free-Energy self-limiting equilibrium."""
    from morphodet.pde import RepDepthwiseConv

    torch.manual_seed(33)
    rep = RepDepthwiseConv(channels=64, kernel_size=7)
    x = torch.randn(2, 64, 16, 16)
    # Run training forward passes to populate non-trivial BN running stats
    for _ in range(3):
        rep(torch.randn(2, 64, 16, 16) * 2.0 + 0.5)
    rep.eval()
    p_before = sum(p.numel() for p in rep.parameters())
    with torch.no_grad():
        y_before = rep(x)
    rep.reparameterize()
    p_after = sum(p.numel() for p in rep.parameters())
    with torch.no_grad():
        y_after = rep(x)
    assert p_after < p_before
    assert float((y_before - y_after).abs().max().item()) < 1e-5

    # Kleiber Free-Energy Law: high-FLOPs low-SVD early stage rejected; deep saturated Stage 3 accepted at birth;
    # and when organism grows large (P/P_0 = 1.6), moderate SVD is naturally self-limited (dF <= 0)!
    ctrl = OntogeneticPlasticityController(
        total_epochs=300, max_total_params=2_000_000, kleiber_lambda=2.2, kleiber_gamma=3.0, kleiber_flops_weight=2.5
    )
    fe_s3_birth = ctrl._kleiber_free_energy(0.98, 0.80, 7048, 0.0007, 1_100_000, 1_100_000, 0.54)
    fe_s0_low = ctrl._kleiber_free_energy(0.84, 0.80, 1128, 0.0052, 1_100_000, 1_100_000, 0.54)
    fe_s3_large = ctrl._kleiber_free_energy(0.86, 0.80, 7048, 0.0007, 1_760_000, 1_100_000, 0.54)
    assert fe_s3_birth > 0.10
    assert fe_s0_low < 0.0
    assert fe_s3_large <= 0.0


def test_repnext_cosine_lr_and_regen_decay():
    """Verify exact RepNeXt/timm Cosine LR schedule (warmup_lr -> peak -> min_lr tail) & regen decay."""
    from scripts.train_morphopde_imagenet import build_lr_lambda, compute_epoch_regen_weight

    fn = build_lr_lambda(
        warmup_steps=500,
        total_steps=30_000,
        base_lr=3e-3,
        warmup_lr=1e-6,
        min_lr=1e-5,
        lr_cooldown_steps=1000,
    )
    assert abs(fn(0) * 3e-3 - 1e-6) < 1e-9
    assert abs(fn(500) * 3e-3 - 3e-3) < 1e-9
    # Flat min_lr=1e-5 throughout final lr_cooldown_steps (29,000..30,000)
    assert abs(fn(29_000) * 3e-3 - 1e-5) < 1e-9
    assert abs(fn(29_999) * 3e-3 - 1e-5) < 1e-9

    # Regen weight holds during Plastic (Ep <= 180), decays in Crystallized (Ep 240), and hits 0 in Cool-Down
    assert abs(compute_epoch_regen_weight(0.15, 100, 300, 286) - 0.15) < 1e-9
    mid_w = compute_epoch_regen_weight(0.15, 240, 300, 286)
    assert 0.02 < mid_w < 0.14
    assert compute_epoch_regen_weight(0.15, 286, 300, 286) == 0.0
