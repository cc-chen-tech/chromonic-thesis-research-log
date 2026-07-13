import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
)


def _explicit_population(propagator, lambda_effective, beta, stacking_energy):
    lengths = propagator.lengths
    densities = np.exp(
        -beta * stacking_energy
        - lambda_effective * lengths
        + propagator.log_partition_factors
    )
    molecular_weights = lengths * densities
    return (
        float(np.sum(densities)),
        float(np.sum(molecular_weights)),
        float(np.dot(lengths, molecular_weights)),
        molecular_weights @ propagator.segment_odf_coefficients,
    )


def test_spectral_population_reproduces_explicit_long_sum_and_all_modes():
    basis = even_legendre_wlc_basis(12, 96)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.arange(1, 501, dtype=float),
        field_coefficients=np.array([-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]),
        persistence_length=10.0,
    )
    population = evaluate_chapter5_wlc_spectral_population(
        propagator=propagator,
        lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
    )
    explicit = _explicit_population(propagator, 2.0, 1.0, 0.3)

    assert population.aggregate_density == pytest.approx(explicit[0], rel=2e-14)
    assert population.molecular_density == pytest.approx(explicit[1], rel=2e-14)
    assert population.second_length_moment == pytest.approx(
        explicit[2], rel=2e-14
    )
    assert np.allclose(
        population.molecular_mode_densities,
        explicit[3],
        rtol=2e-13,
        atol=2e-13,
    )
    assert population.molecular_mode_densities[0] == pytest.approx(
        population.molecular_density,
        rel=2e-14,
    )
    assert np.allclose(
        population.total_segment_odf_coefficients,
        explicit[3] / explicit[1],
        rtol=2e-13,
        atol=2e-13,
    )


def test_spectral_tail_is_complete_population_minus_retained_lengths():
    basis = even_legendre_wlc_basis(12, 96)
    field = np.array([-1.0, 0.08, -0.015, 0.003, 0.0, 0.0])
    retained = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.arange(1, 21, dtype=float),
        field_coefficients=field,
        persistence_length=8.0,
    )
    full = evaluate_chapter5_wlc_spectral_population(
        retained, 1.8, 1.0, 0.4
    )
    tail = evaluate_chapter5_wlc_spectral_population(
        retained,
        1.8,
        1.0,
        0.4,
        minimum_length=21,
    )
    explicit = _explicit_population(retained, 1.8, 1.0, 0.4)

    assert tail.minimum_length == 21
    assert tail.aggregate_density == pytest.approx(
        full.aggregate_density - explicit[0], rel=2e-13, abs=2e-14
    )
    assert tail.molecular_density == pytest.approx(
        full.molecular_density - explicit[1], rel=2e-13, abs=2e-14
    )
    assert tail.second_length_moment == pytest.approx(
        full.second_length_moment - explicit[2], rel=2e-13, abs=2e-14
    )
    assert np.allclose(
        tail.molecular_mode_densities,
        full.molecular_mode_densities - explicit[3],
        rtol=2e-12,
        atol=2e-13,
    )


@pytest.mark.parametrize("minimum_length", [0, 1.5, np.nan])
def test_spectral_population_rejects_invalid_minimum_length(minimum_length):
    basis = even_legendre_wlc_basis(4, 48)
    propagator = evaluate_chapter5_wlc_propagator(
        basis, np.array([1.0]), np.zeros(2), 10.0
    )

    with pytest.raises((TypeError, ValueError), match="minimum_length"):
        evaluate_chapter5_wlc_spectral_population(
            propagator, 1.0, 1.0, 0.0, minimum_length=minimum_length
        )


@pytest.mark.parametrize(
    ("lambda_effective", "beta", "stacking_energy", "message"),
    [
        (0.0, 1.0, 0.0, "normalizable"),
        (1.0, 0.0, 0.0, "beta"),
        (1.0, 1.0, np.nan, "stacking_energy"),
    ],
)
def test_spectral_population_rejects_invalid_thermodynamic_controls(
    lambda_effective, beta, stacking_energy, message
):
    basis = even_legendre_wlc_basis(4, 48)
    propagator = evaluate_chapter5_wlc_propagator(
        basis, np.array([1.0]), np.zeros(2), 10.0
    )

    with pytest.raises(ValueError, match=message):
        evaluate_chapter5_wlc_spectral_population(
            propagator,
            lambda_effective,
            beta,
            stacking_energy,
        )
