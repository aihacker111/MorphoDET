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

    # Give non-zero U & dynamic gene_gate weights so LoRA + hormone gating are both active before resizing
    with torch.no_grad():
        model.pde.reaction.epi_in[0].u.normal_(0.0, 0.1)
        model.pde.reaction.epi_out[0].u.normal_(0.0, 0.1)
        model.pde.reaction.epi_in[0].gene_gate.weight.normal_(0.0, 0.1)
        model.pde.reaction.epi_in[0].gene_gate.bias.normal_(0.0, 0.1)
        model.pde.reaction.epi_out[0].gene_gate.weight.normal_(0.0, 0.1)
        model.pde.reaction.epi_out[0].gene_gate.bias.normal_(0.0, 0.1)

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
    # Verify AdamW state matches resized shapes (u, v, and gene_gate) & steps cleanly
    new_u = model.pde.reaction.epi_in[0].u
    new_gw = model.pde.reaction.epi_in[0].gene_gate.weight
    assert opt.state[new_u]["exp_avg"].shape == new_u.shape
    assert opt.state[new_gw]["exp_avg"].shape == new_gw.shape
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
    """Verify Continuous Intra-Epoch Self-Evolution (Dual-EMA plateau + Grace Period + Envelope)."""
    torch.manual_seed(7)
    cfg = MorphoPDEConfig.preset("micro")
    model = MorphoPDENet(config=cfg, num_classes=10, neck_dim=128)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.015},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=2e-3,
    )

    # Simulate an organism with 100 total steps, warmup=5, refractory=10, grace=20
    ctrl = OntogeneticPlasticityController(
        total_epochs=10,
        max_detector_params=cfg.max_detector_params,
        total_steps=100,
        warmup_steps=5,
        refractory_steps=10,
        grace_steps=20,
    )
    assert ctrl.continuous_mode

    # Saturate step 0 so Neurogenesis wants to grow dynamic genes at step 0
    with torch.no_grad():
        model.pde.reaction.epi_in[0].u.fill_(0.2)
        model.pde.reaction.epi_out[0].u.fill_(0.2)

    # Feed flat plateau loss for 20 steps -> triggers Dual-EMA plateau inside Epoch 1!
    for s in range(1, 20):
        ctrl.record_step_loss(3.0, num_steps=1)

    ctrl.record_telemetry({"coarse_residual": 0.35, "macro_residual": 0.05, "amr_coverage": 0.65})
    ev1 = ctrl.maybe_evolve_step(global_step=20, epoch=1, model=model, optimizer=opt, ema=ema)
    assert ev1 is not None
    assert ev1.phase == "plastic"
    assert "dual_ema_plateau" in ev1.trigger
    assert ev1.est_detector_params <= ev1.envelope_budget <= cfg.max_detector_params

    # Refractory Law: step 25 (< 20 + 10) must NOT evolve again
    assert ctrl.maybe_evolve_step(global_step=25, epoch=1, model=model, optimizer=opt, ema=ema) is None

    # Save & restore controller state (verifies --resume continuity)
    saved_state = ctrl.state_dict()
    ctrl2 = OntogeneticPlasticityController(
        total_epochs=10,
        max_detector_params=cfg.max_detector_params,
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

    # Verify evolved dynamic-gene backbone transfers 1:1 (0 skipped) to MorphoPDEDetector
    ckpt_p = tmp_path / "evolved_dynamic.pt"
    torch.save({"pde_config": model.config.to_dict(), "backbone_state_dict": ema.ema.backbone_state_dict()}, ckpt_p)
    det = MorphoPDEDetector(config=MorphoPDEConfig.from_dict(model.config.to_dict()), num_classes=80)
    loaded, skipped = det.load_pretrained_backbone(ckpt_p)
    assert len(loaded) > 20 and len(skipped) == 0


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
