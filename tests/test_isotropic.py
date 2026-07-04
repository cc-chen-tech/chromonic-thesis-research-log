import numpy as np

import chromonic.isotropic as isotropic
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


def test_log_factor_stack_distribution_recovers_stack_only_with_zero_factors():
    baseline = stack_only_distribution(1000.0, beta=1.0, stacking_energy=1.4, lmax=12)
    coupled = isotropic.log_factor_stack_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        log_factors=np.zeros(12),
    )

    assert np.isclose(coupled.lambda_1, baseline.lambda_1)
    assert np.allclose(coupled.aggregate_counts, baseline.aggregate_counts)
    assert np.isclose(coupled.average_length, baseline.average_length)


def test_increasing_log_factors_shift_length_distribution_to_longer_rods():
    baseline = stack_only_distribution(1000.0, beta=1.0, stacking_energy=1.4, lmax=12)
    lengths = np.arange(1, 13, dtype=float)
    log_factors = 0.015 * lengths * lengths
    coupled = isotropic.log_factor_stack_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        log_factors=log_factors,
    )

    constraint = np.sum(
        np.exp(log_factors - coupled.beta * (coupled.stacking_energy + coupled.lambda_1 * coupled.lengths))
    )

    assert np.isclose(coupled.total_molecules, 1000.0)
    assert np.isclose(constraint, 1.0)
    assert coupled.average_length > baseline.average_length


def test_translation_distribution_conserves_total_molecules():
    dist = isotropic.translation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=2.0,
        theta=0.1,
        lmax=300,
    )

    assert np.isclose(dist.total_molecules, 1000.0, rtol=1e-12)
    assert dist.total_aggregates > 0
    assert np.all(dist.aggregate_counts >= 0)


def test_translation_distribution_satisfies_chapter_3_2_constraint():
    beta = 1.2
    stacking_energy = 1.7
    theta = 0.3
    dist = isotropic.translation_distribution(
        total_molecules=1000.0,
        beta=beta,
        stacking_energy=stacking_energy,
        theta=theta,
        lmax=400,
    )

    weights = dist.lengths ** 1.5 * np.exp(-beta * dist.lambda_1 * dist.lengths)
    lhs = theta * beta ** -1.5 * np.exp(-beta * stacking_energy) * np.sum(weights)
    assert np.isclose(lhs, 1.0, rtol=1e-11)


def test_translation_average_length_increases_with_stacking_energy():
    beta = 1.0
    low = isotropic.translation_distribution(1000.0, beta, stacking_energy=0.5, theta=0.1, lmax=300)
    high = isotropic.translation_distribution(1000.0, beta, stacking_energy=2.0, theta=0.1, lmax=300)

    assert high.average_length > low.average_length


def test_translation_average_length_decreases_with_theta():
    beta = 1.0
    low_theta = isotropic.translation_distribution(1000.0, beta, stacking_energy=2.0, theta=0.05, lmax=300)
    high_theta = isotropic.translation_distribution(1000.0, beta, stacking_energy=2.0, theta=0.5, lmax=300)

    assert low_theta.average_length > high_theta.average_length


def test_rotation_distribution_conserves_total_molecules():
    dist = isotropic.rotation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=2.0,
        theta=0.01,
        gamma=0.5,
        lmax=300,
    )

    assert np.isclose(dist.total_molecules, 1000.0, rtol=1e-12)
    assert dist.total_aggregates > 0
    assert np.all(dist.aggregate_counts >= 0)


def test_rotation_distribution_satisfies_chapter_3_3_constraint():
    beta = 1.2
    stacking_energy = 1.7
    theta = 0.03
    gamma = 0.4
    dist = isotropic.rotation_distribution(
        total_molecules=1000.0,
        beta=beta,
        stacking_energy=stacking_energy,
        theta=theta,
        gamma=gamma,
        lmax=400,
    )

    ltail = dist.lengths[1:]
    weighted_sum = np.exp(-beta * dist.lambda_1) + gamma * np.sum(
        ltail**3 * (ltail - 1.0) ** 2 * np.exp(-beta * dist.lambda_1 * ltail)
    )
    lhs = theta * beta**-3.0 * np.exp(-beta * stacking_energy) * weighted_sum
    assert np.isclose(lhs, 1.0, rtol=1e-11)


def test_rotation_average_length_increases_with_stacking_energy():
    beta = 1.0
    low = isotropic.rotation_distribution(
        1000.0, beta, stacking_energy=0.5, theta=0.01, gamma=0.5, lmax=300
    )
    high = isotropic.rotation_distribution(
        1000.0, beta, stacking_energy=2.0, theta=0.01, gamma=0.5, lmax=300
    )

    assert high.average_length > low.average_length


def test_rotation_average_length_decreases_with_gamma_for_baseline_parameters():
    beta = 1.0
    low_gamma = isotropic.rotation_distribution(
        1000.0, beta, stacking_energy=2.0, theta=0.01, gamma=0.1, lmax=300
    )
    high_gamma = isotropic.rotation_distribution(
        1000.0, beta, stacking_energy=2.0, theta=0.01, gamma=2.0, lmax=300
    )

    assert low_gamma.average_length > high_gamma.average_length


def test_stack_only_derivative_identity_matches_chapter_3_112():
    identity = isotropic.derivative_identity(
        model="stack",
        beta=1.0,
        stacking_energy=1.4,
        total_molecules=1000.0,
        lmax=500,
    )

    assert np.isclose(identity.left_hand_side, 1.4, rtol=1e-5)
    assert abs(identity.residual) < 1e-5


def test_translation_derivative_identity_matches_chapter_3_113():
    beta = 1.0
    stacking_energy = 1.4
    identity = isotropic.derivative_identity(
        model="translation",
        beta=beta,
        stacking_energy=stacking_energy,
        total_molecules=1000.0,
        theta=0.1,
        lmax=500,
    )

    expected = stacking_energy + 1.5 / beta
    assert np.isclose(identity.left_hand_side, expected, rtol=1e-5)
    assert abs(identity.residual) < 1e-5


def test_rotation_derivative_identity_matches_chapter_3_114():
    beta = 1.0
    stacking_energy = 1.4
    identity = isotropic.derivative_identity(
        model="rotation",
        beta=beta,
        stacking_energy=stacking_energy,
        total_molecules=1000.0,
        theta=0.01,
        gamma=0.5,
        lmax=500,
    )

    expected = stacking_energy + 3.0 / beta
    assert np.isclose(identity.left_hand_side, expected, rtol=1e-5)
    assert abs(identity.residual) < 1e-5
