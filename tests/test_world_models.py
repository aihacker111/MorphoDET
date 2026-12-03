"""Unit tests for the 3 World Model pillars:
1. Architectural World Model (Dreamer-DNA multi-step imagination rollouts)
2. Online Developmental Mitosis Growth (Weight-Preserving Micro -> Pico -> Nano)
3. Morpho-JEPA Latent Visual World Model (Masked Cellular Regeneration under BF16 AMP)
"""

import random
from pathlib import Path

import torch

from morphodet.evolution.world_model import (
    ArchitecturalWorldModel,
    EvolutionTrajectory,
    compute_asymptotic_score,
)
from morphodet.genome import MorphoGenome
from morphodet.losses.jepa import MorphoJEPARegenerator
from morphodet.models import MorphoClassifier, MorphoDet, grow_from_checkpoint, grow_organism_weights
from morphodet.utils.ema import ModelEMA


def test_architectural_world_model_fit_and_imagination_rollouts():
    rng = random.Random(7)
    wm = ArchitecturalWorldModel(ensemble_size=3, latent_dim=32, seed=7)

    p0 = MorphoGenome.preset("micro")
    p1 = MorphoGenome.preset("pico")
    p2 = MorphoGenome.preset("nano")
    c0 = p0.mutate(0.35, rng=rng)
    c1 = p1.mutate(0.35, rng=rng)
    c2 = p2.mutate(0.35, rng=rng)

    trajs = [
        (p0, None, 443_000, 0.72, 4.5, 2.8, 0.12),
        (p1, None, 941_000, 1.35, 4.5, 2.4, 0.14),
        (p2, None, 1_887_000, 2.06, 4.5, 2.1, 0.13),
        (c0, p0, 460_000, 0.75, 4.5, 2.6, 0.15),
        (c1, p1, 920_000, 1.30, 4.5, 2.2, 0.16),
        (c2, p2, 1_850_000, 2.00, 4.5, 1.9, 0.17),
    ]
    seen = set()
    for g, par, params, gf, le, ll, top1 in trajs:
        seen.add(g.genome_id())
        asym = compute_asymptotic_score(top1, le, ll, g, params, max_params=2_000_000)
        wm.observe(EvolutionTrajectory(g, par, params, gf, le, ll, top1, asym))

    wm.fit(epochs=30)
    assert wm.is_fitted

    seeds = [(p1, 941_000, 1.35), (p2, 1_887_000, 2.06)]
    imagined = wm.imagine_rollouts(seeds, seen_ids=seen, rng=rng, horizon=3, beam_width=4, branch_factor=3)
    assert len(imagined) > 0
    for child_g, root_p, ucb in imagined:
        assert child_g.genome_id() not in seen
        assert isinstance(root_p, MorphoGenome)
        assert np.isfinite_val(ucb)


def np_isfinite(x: float) -> bool:
    import math
    return math.isfinite(x)


# Alias helper used above
class _NPHelper:
    @staticmethod
    def isfinite_val(x: float) -> bool:
        return np_isfinite(x)


np = _NPHelper


def test_weight_preserving_mitosis_growth_micro_to_pico_to_nano(tmp_path: Path):
    torch.manual_seed(0)
    g_micro = MorphoGenome.preset("micro")
    g_pico = MorphoGenome.preset("pico")
    g_nano = MorphoGenome.preset("nano")

    # 1. Exact function preservation when growing ONLY epigenetic_rank (8 -> 24)
    g_micro_r24 = MorphoGenome.from_dict({**g_micro.to_dict(), "epigenetic_rank": 24})
    clf_base = MorphoClassifier(genome=g_micro, num_classes=10, neck_dim=128).eval()
    clf_r24 = MorphoClassifier(genome=g_micro_r24, num_classes=10, neck_dim=128).eval()
    exact, grown, fresh = grow_organism_weights(clf_base.state_dict(), clf_r24)
    assert grown > 0
    assert fresh == 0
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(clf_base(x), clf_r24(x), atol=1e-4)

    # 2. Full cross-tier Mitosis: Micro (0.5M) -> Pico (1.0M) -> Nano (2.0M) via checkpoint
    ckpt_micro = tmp_path / "micro.pt"
    torch.save({"genome": g_micro.to_dict(), "ema_state_dict": clf_base.state_dict()}, ckpt_micro)

    clf_pico = MorphoClassifier(genome=g_pico, num_classes=10, neck_dim=128)
    ex1, gr1, fr1, pg1 = grow_from_checkpoint(ckpt_micro, clf_pico)
    assert pg1 is not None and pg1.genome_id() == g_micro.genome_id()
    assert ex1 + gr1 > 50 and fr1 == 0

    out_pico = clf_pico(x)
    assert out_pico.shape == (2, 10) and torch.isfinite(out_pico).all()
    out_pico.pow(2).mean().backward()
    assert clf_pico.morpho_cell.mixing.in_proj.weight.grad is not None

    clf_nano = MorphoClassifier(genome=g_nano, num_classes=10, neck_dim=128)
    ex2, gr2, fr2 = grow_organism_weights(clf_pico.state_dict(), clf_nano)
    assert ex2 + gr2 > 50 and fr2 == 0
    out_nano = clf_nano(x)
    assert out_nano.shape == (2, 10) and torch.isfinite(out_nano).all()


def test_morpho_jepa_regenerator_classifier_and_detector_bf16_amp():
    g = MorphoGenome.preset("micro")
    x = torch.randn(4, 3, 128, 128)

    # 1. MorphoClassifier + EMA + JEPA under BF16 autocast
    clf = MorphoClassifier(genome=g, num_classes=10, neck_dim=128)
    ema_clf = ModelEMA(clf, decay=0.99)
    jepa = MorphoJEPARegenerator(channels=g.channels, mask_ratio=0.40, subsample_ratio=0.50)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        jepa_out = jepa(x, student_model=clf, target_model=ema_clf.ema)
    loss_j = jepa_out["loss_jepa"]
    assert torch.isfinite(loss_j) and loss_j.item() > 0.0
    loss_j.backward()

    assert clf.retina.entry[0].weight.grad is not None
    assert clf.morpho_cell.mixing.in_proj.weight.grad is not None
    assert clf.macro_stage is not None and clf.macro_stage.sh_attn.proj.weight.grad is not None
    assert jepa.mask_token.grad is not None
    assert all(p.grad is None for p in ema_clf.ema.parameters())

    # 2. MorphoDet + JEPA under BF16 autocast
    det = MorphoDet(genome=g, num_classes=10)
    ema_det = ModelEMA(det, decay=0.99)
    jepa_det = MorphoJEPARegenerator(channels=g.channels, mask_ratio=0.40, subsample_ratio=0.50)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        jepa_det_out = jepa_det(x, student_model=det, target_model=ema_det.ema)
    assert torch.isfinite(jepa_det_out["loss_jepa"])
    jepa_det_out["loss_jepa"].backward()
    assert det.morpho_cell.mixing.in_proj.weight.grad is not None
