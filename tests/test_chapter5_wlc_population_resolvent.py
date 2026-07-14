from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
    spectral_geometric_divided_difference,
    spectral_geometric_moments,
)
from chromonic.chapter5_wlc_population_resolvent import (
    evaluate_chapter5_wlc_population_resolvent_bound,
)


def _source():
    basis = even_legendre_wlc_basis(12, 160)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array(
            [-1.2, 0.11, -0.025, 0.006, -0.001, 0.0002]
        ),
        persistence_length=30.0,
    )
    lambda_effective = propagator.dominant_eigenvalue + 0.2
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    return propagator, population, lambda_effective


def _direct_density_matrix(propagator, lambda_effective):
    eigenvalues = np.asarray(propagator.eigenvalues, dtype=float)
    projections = np.asarray(propagator.eigenvectors[0], dtype=float)
    exponents = eigenvalues - float(lambda_effective)
    _, masses, _ = spectral_geometric_moments(exponents, 1)
    divided = spectral_geometric_divided_difference(exponents, 1)
    normalization = float(np.dot(projections**2, masses))
    return (
        projections[:, None]
        * projections[None, :]
        * divided
        / normalization
    )


@pytest.mark.parametrize(
    ("tau", "spacing"),
    [(1.0e-6, 3.0e-6), (0.01, 0.03), (0.2, 0.7), (2.0, 20.0)],
)
def test_dominant_cross_scalar_inequality(tau, spacing):
    count = lambda value: 1.0 / np.expm1(value)
    mass = lambda value: np.exp(value) / np.expm1(value) ** 2
    divided = (count(tau) - count(tau + spacing)) / spacing

    assert divided / mass(tau) <= tau / spacing * (1.0 + 2e-12)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (1.0e-6, 1.0e-6),
        (1.0e-6, 0.1),
        (0.03, 0.7),
        (2.0, 20.0),
        (20.0, 20.0),
    ],
)
def test_excited_divided_difference_scalar_inequality(left, right):
    count = lambda value: 1.0 / np.expm1(value)
    mass = lambda value: np.exp(value) / np.expm1(value) ** 2
    if left == right:
        divided = mass(left)
    else:
        divided = (count(left) - count(right)) / (right - left)

    assert divided <= (1.0 / (left * right)) * (1.0 + 2e-12)


@pytest.mark.parametrize("tau", [1.0e-6, 0.01, 0.2, 2.0, 20.0])
def test_dominant_mass_inverse_scalar_inequality(tau):
    mass = np.exp(tau) / np.expm1(tau) ** 2

    assert 1.0 / mass <= np.exp(tau) * tau**2 * (1.0 + 2e-12)


def test_resolvent_bound_matches_independent_density_matrix_and_blocks():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    density = _direct_density_matrix(propagator, lambda_effective)
    dominant = result.dominant_index
    projector = np.zeros_like(density)
    projector[dominant, dominant] = 1.0
    cross = np.zeros_like(density)
    cross[dominant, :dominant] = density[dominant, :dominant]
    cross[:dominant, dominant] = density[:dominant, dominant]
    excited = np.zeros_like(density)
    excited[:dominant, :dominant] = density[:dominant, :dominant]
    normalization = np.zeros_like(density)
    normalization[dominant, dominant] = density[dominant, dominant] - 1.0

    assert np.allclose(result.population_density_matrix, density, atol=2e-15)
    assert np.allclose(result.cross_block, cross, atol=2e-15)
    assert np.allclose(result.excited_block, excited, atol=2e-15)
    assert result.dominant_normalization_defect == pytest.approx(
        density[dominant, dominant] - 1.0,
        abs=2e-15,
    )
    assert np.vdot(cross, excited) == pytest.approx(0.0, abs=2e-15)
    assert np.vdot(cross, normalization) == pytest.approx(0.0, abs=2e-15)
    assert np.vdot(excited, normalization) == pytest.approx(0.0, abs=2e-15)
    assert np.trace(density) == pytest.approx(1.0, abs=result.identity_budget)
    assert result.cross_frobenius_norm <= (
        result.cross_frobenius_bound + result.bound_allowance
    )
    assert result.excited_frobenius_norm <= (
        result.second_order_frobenius_bound + result.bound_allowance
    )
    assert abs(result.dominant_normalization_defect) <= (
        result.second_order_frobenius_bound + result.bound_allowance
    )
    assert result.total_frobenius_norm <= (
        result.total_frobenius_bound + result.bound_allowance
    )
    assert result.coefficient_remainder_norm <= (
        result.coefficient_remainder_bound + result.bound_allowance
    )
    assert result.status == "closed"


def test_resolvent_coefficient_map_matches_independent_gaunt_contraction():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    eigenvectors = np.asarray(propagator.eigenvectors, dtype=float)
    transformed = np.array(
        [
            eigenvectors.T @ tensor @ eigenvectors
            for tensor in propagator.basis.gaunt_tensors
        ]
    )
    density = np.asarray(result.population_density_matrix)
    direct = np.einsum("kij,ji->k", transformed, density)
    dominant = transformed[:, result.dominant_index, result.dominant_index]

    assert np.allclose(
        direct,
        population.total_segment_odf_coefficients,
        atol=result.coefficient_budget,
    )
    assert np.allclose(
        result.coefficient_remainder,
        direct - dominant,
        atol=result.coefficient_budget,
    )
    assert result.coefficient_map_norm == pytest.approx(
        np.linalg.norm(transformed.reshape(len(transformed), -1), ord=2),
        rel=2e-15,
    )


def test_resolvent_bound_is_invariant_to_eigenvector_signs():
    propagator, population, lambda_effective = _source()
    baseline = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    signs = np.where(np.arange(len(propagator.eigenvalues)) % 2, -1.0, 1.0)
    flipped = replace(
        propagator,
        eigenvectors=np.asarray(propagator.eigenvectors) * signs[None, :],
    )
    actual = evaluate_chapter5_wlc_population_resolvent_bound(
        flipped,
        population,
        lambda_effective,
    )

    assert actual.reduced_resolvent_constant == pytest.approx(
        baseline.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert actual.total_frobenius_norm == pytest.approx(
        baseline.total_frobenius_norm,
        rel=2e-15,
    )
    assert np.allclose(
        actual.coefficient_remainder,
        baseline.coefficient_remainder,
        atol=2e-15,
    )


def test_resolvent_result_is_frozen_and_arrays_are_read_only():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )

    with pytest.raises(FrozenInstanceError):
        result.tail_gap = 1.0
    for values in (
        result.population_density_matrix,
        result.cross_block,
        result.excited_block,
        result.coefficient_remainder,
    ):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0.0
