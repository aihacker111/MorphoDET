"""Unit tests for MAP-Elites archive, Pareto extraction, and end-to-end mini evolution."""

from torch.utils.data import DataLoader

from morphodet.data import SyntheticDetectionDataset, detection_collate_fn
from morphodet.evolution import EvolutionaryEngine, FastLifeEvaluator, MAPElitesArchive
from morphodet.genome import MorphoGenome
from morphodet.losses import SyntheticTeacher


def test_map_elites_archive_niche_and_pareto(tmp_path):
    archive = MAPElitesArchive(param_bins=[150, 300], latency_bins_ms=[10.0, 25.0])
    g1 = MorphoGenome(channels=48)
    g2 = MorphoGenome(channels=64)
    g3 = MorphoGenome(channels=96)

    assert archive.try_add(g1, fitness=0.5, accuracy_score=0.55, val_loss=1.2, params=110_000, gflops=0.2, latency_ms=6.0, generation=0)
    # Better organism in same niche replaces g1
    assert archive.try_add(g2, fitness=0.7, accuracy_score=0.75, val_loss=0.9, params=120_000, gflops=0.25, latency_ms=7.0, generation=1)
    # Worse organism in same niche is rejected
    assert not archive.try_add(g1, fitness=0.4, accuracy_score=0.45, val_loss=1.5, params=115_000, gflops=0.22, latency_ms=6.5, generation=1)
    # Larger, higher-accuracy organism occupies another niche and joins Pareto frontier
    assert archive.try_add(g3, fitness=0.8, accuracy_score=0.90, val_loss=0.5, params=280_000, gflops=0.8, latency_ms=18.0, generation=1)

    frontier = archive.pareto_frontier()
    assert len(frontier) == 2
    assert archive.best().genome == g3

    save_file = tmp_path / "archive.json"
    archive.save(save_file)
    reloaded = MAPElitesArchive.load(save_file)
    assert len(reloaded.grid) == len(archive.grid)
    assert reloaded.best().genome.genome_id() == g3.genome_id()


def test_mini_evolution_engine_end_to_end(tmp_path):
    train_ds = SyntheticDetectionDataset(num_samples=16, img_size=128, num_classes=3, seed=1)
    val_ds = SyntheticDetectionDataset(num_samples=8, img_size=128, num_classes=3, seed=2)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=detection_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=detection_collate_fn)

    evaluator = FastLifeEvaluator(
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=3,
        img_size=128,
        device="cpu",
        train_steps=2,
        eval_batches=1,
        benchmark_runs=2,
        warmup_runs=1,
        teacher=SyntheticTeacher(out_channels=64),
    )
    engine = EvolutionaryEngine(evaluator=evaluator, seed=42)
    out_file = tmp_path / "evo_archive.json"
    archive = engine.run(
        initial_population=2,
        generations=1,
        children_per_gen=2,
        save_path=out_file,
        verbose=False,
    )
    assert len(engine.history) == 4
    assert len(archive.grid) >= 1
    assert out_file.exists()


def test_zero_cost_proxy_and_bop_elites_surrogate():
    import random

    from morphodet.evolution import BOPElitesSurrogate, evaluate_zero_cost_proxy

    rng = random.Random(99)
    genomes = [MorphoGenome.random(rng) for _ in range(5)]
    scores = [evaluate_zero_cost_proxy(g, num_classes=5, img_size=128) for g in genomes]
    for sc in scores:
        assert sc.params > 0
        assert sc.synflow >= 0.0
        assert sc.expressivity >= 0.0

    surrogate = BOPElitesSurrogate()
    surrogate.fit(genomes, [s.combined for s in scores])
    assert surrogate.is_fitted
    mean, std, ucb = surrogate.predict(MorphoGenome.random(rng))
    assert std > 0.0
    assert ucb >= mean
