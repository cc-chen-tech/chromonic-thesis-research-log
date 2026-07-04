import numpy as np

from chromonic.isotropic import (
    infinite_cutoff_average_length,
    stack_only_distribution,
)


def test_stack_only_distribution_conserves_total_molecules():
    dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=2.0,
        lmax=200,
    )

    assert np.isclose(dist.total_molecules, 1000.0, rtol=1e-12)
    assert dist.total_aggregates > 0
    assert np.all(dist.aggregate_counts >= 0)


def test_stack_only_average_length_matches_large_cutoff_benchmark():
    beta = 0.8
    stacking_energy = 1.3
    dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=500,
    )

    expected = infinite_cutoff_average_length(beta, stacking_energy)
    assert np.isclose(dist.average_length, expected, rtol=1e-6)


def test_average_length_increases_with_stacking_energy():
    beta = 1.0
    low = stack_only_distribution(1000.0, beta, stacking_energy=0.5, lmax=300)
    high = stack_only_distribution(1000.0, beta, stacking_energy=2.0, lmax=300)

    assert high.average_length > low.average_length
