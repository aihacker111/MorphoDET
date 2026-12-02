"""Unit tests for MorphoGenome validation, serialization, mutation, and crossover."""

import random

import pytest

from morphodet.genome import MorphoGenome


def test_default_genome_valid_and_deterministic_id():
    g1 = MorphoGenome()
    g2 = MorphoGenome.from_json(g1.to_json())
    assert g1 == g2
    assert g1.genome_id() == g2.genome_id()
    assert g1.total_morpho_steps == g1.coarse_steps + g1.fine_steps


def test_random_mutation_and_crossover_always_valid():
    rng = random.Random(123)
    for _ in range(30):
        pa = MorphoGenome.random(rng)
        pb = MorphoGenome.random(rng)
        child = MorphoGenome.crossover(pa, pb, rng=rng)
        mutated = child.mutate(mutation_rate=0.5, rng=rng)
        mutated.validate()
        assert len(mutated.perception_ops) >= 1
        assert mutated.channels % mutated.num_heads == 0


def test_invalid_genome_raises():
    with pytest.raises(ValueError):
        MorphoGenome(channels=33)
    with pytest.raises(ValueError):
        MorphoGenome(perception_ops=[])
    with pytest.raises(ValueError):
        MorphoGenome(mixing_op="unknown_op")
    with pytest.raises(ValueError):
        MorphoGenome(keep_ratio=0.01)
