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
from morphodet.pde.plasticity import _resize_lora_module
from morphodet.utils.ema import ModelEMA


def test_morphopde_three_tiers_budgets_and_homeostasis():
    limits = {"micro": 500_000, "pico": 1_000_000, "nano": 2_000_000}
    x_cls = torch.randn(2, 3, 224, 224)
    x_det = torch.randn(1, 3, 128, 128)

    for tier, cap in limits.items():
        cfg = MorphoPDEConfig.preset(tier)
        det = MorphoPDEDetector(config=cfg, num_classes=80)
        tot = det.parameter_breakdown()["total"]
        assert tot <= cap, f"{tier} exceeded {cap:,d}: got {tot:,d}"

        clf = MorphoPDENet(config=cfg, num_classes=20, neck_dim=256).eval()
        assert clf.estimated_detector_params() == tot
        with torch.no_grad():
            y0 = clf(x_cls, extra_fine_steps=0)
            y2 = clf(x_cls, extra_fine_steps=2)  # Homeostatic test-time persistence
        assert y0.shape == (2, 20) and torch.isfinite(y0).all()
        assert y2.shape == (2, 20) and torch.isfinite(y2).all()

        out_det = det(x_det)
        assert out_det["pred_logits"].shape == (1, cfg.num_agents, 80)
        assert torch.isfinite(out_det["pred_boxes"]).all()


def test_neurogenesis_rank_growth_exact_function_preservation_and_adamw_state():
    torch.manual_seed(0)
    cfg = MorphoPDEConfig.preset("micro")
    model = MorphoPDENet(config=cfg, num_classes=10, neck_dim=128)

    # Give non-zero U weights so LoRA actually contributes before resizing
    with torch.no_grad():
        model.pde.reaction.epi_in[0].u.normal_(0.0, 0.1)
        model.pde.reaction.epi_out[0].u.normal_(0.0, 0.1)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 128, 128)
    # Populate AdamW exp_avg & exp_avg_sq state
    model(x).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        y_before = model(x)

    # Exact function-preserving Neurogenesis: r = 12 -> 16
    _resize_lora_module(model.pde.reaction.epi_in[0], new_rank=16, optimizer=opt)
    _resize_lora_module(model.pde.reaction.epi_out[0], new_rank=16, optimizer=opt)

    with torch.no_grad():
        y_after = model(x)

    assert torch.allclose(y_before, y_after, atol=1e-5), "Rank growth broke exact function preservation!"
    # Verify AdamW state matches resized shapes & steps cleanly
    new_u = model.pde.reaction.epi_in[0].u
    assert opt.state[new_u]["exp_avg"].shape == new_u.shape
    model.train()
    model(x).pow(2).mean().backward()
    opt.step()


def test_ontogenetic_plasticity_full_cycle_with_ema_and_budget_cap(tmp_path: Path):
    torch.manual_seed(42)
    cfg = MorphoPDEConfig.preset("micro")
    model = MorphoPDENet(config=cfg, num_classes=10, neck_dim=128)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.05},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=2e-3,
    )

    # Set up clear saturation on step 0 (all columns high energy) and dead columns on step 1
    with torch.no_grad():
        model.pde.reaction.epi_in[0].u.fill_(0.2)
        model.pde.reaction.epi_out[0].u.fill_(0.2)
        model.pde.reaction.epi_in[1].u.zero_()
        model.pde.reaction.epi_out[1].u.zero_()
        model.pde.reaction.epi_in[1].u[:, :4] = 0.5
        model.pde.reaction.epi_out[1].u[:, :4] = 0.5

    x = torch.randn(2, 3, 128, 128)
    logits, tel = model(x, collect_telemetry=True)
    logits.pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    ema.update(model)

    ctrl = OntogeneticPlasticityController(
        total_epochs=10,
        max_detector_params=cfg.max_detector_params,
        milestones=[2],
        residual_grow_thresh=0.0,  # Trigger depth growth too!
    )
    ctrl.record_telemetry({"coarse_residual": 0.5, "macro_residual": 0.1, "amr_coverage": 0.60})

    event = ctrl.maybe_evolve(epoch=2, model=model, optimizer=opt, ema=ema)
    assert event is not None
    assert len(event.actions) >= 2
    assert model.estimated_detector_params() <= cfg.max_detector_params

    # Post-evolution forward + backward + optimizer.step() + ema.update() MUST stay 100% synchronized
    logits2 = model(x)
    assert torch.isfinite(logits2).all()
    logits2.pow(2).mean().backward()
    opt.step()
    ema.update(model)

    # Verify history JSON saves cleanly
    hist_path = tmp_path / "plasticity.json"
    ctrl.save_history(hist_path)
    assert hist_path.exists()

    # Verify evolved variable-rank + grown-depth backbone transfers 1:1 into MorphoPDEDetector!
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
    assert len(loaded) > 20
    assert len(skipped) == 0
    for k, v in ema.ema.backbone_state_dict().items():
        assert torch.equal(det.state_dict()[k], v)


def test_planarian_regeneration_and_bf16_amp_safety():
    cfg = MorphoPDEConfig.preset("micro")
    x = torch.randn(4, 3, 128, 128)

    clf = MorphoPDENet(config=cfg, num_classes=10, neck_dim=128)
    ema = ModelEMA(clf, decay=0.99)
    regen = PDERegenerationHead(channels=cfg.channels, mask_ratio=0.40, subsample_ratio=0.50)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = clf(x)
        loss_reg = regen(x, student=clf, target=ema.ema)
        total = logits.float().pow(2).mean() + 0.2 * loss_reg

    assert torch.isfinite(total) and loss_reg.item() > 0.0
    total.backward()
    assert clf.stem.entry[0].weight.grad is not None
    assert clf.pde.diffusion.dw_conv.weight.grad is not None
    assert clf.pde.reaction.w_in.weight.grad is not None
    assert regen.mask_token.grad is not None
    assert all(p.grad is None for p in ema.ema.parameters())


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
