from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter6_spherical_annealed import (
    evaluate_chapter6_spherical_annealed_population,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)


def _generic_apolar_log_ratios(sphere):
    x, y, z = sphere.directions.T
    return -0.9 + 0.14 * (x**2 - y**2) + 0.08 * x * y - 0.03 * z**2


def test_annealed_population_matches_explicit_long_geometric_sums():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    log_ratios = _generic_apolar_log_ratios(sphere)
    molecular_density = 0.7
    population = evaluate_chapter6_spherical_annealed_population(
        quadrature=sphere,
        molecular_density=molecular_density,
        log_ratios=log_ratios,
    )

    lengths = np.arange(1, 401, dtype=float)
    terms = np.exp(np.outer(lengths, log_ratios))
    raw_aggregate = np.sum(terms, axis=0)
    raw_molecular = np.einsum("l,ln->n", lengths, terms)
    raw_second = np.einsum("l,ln->n", lengths**2, terms)
    amplitude = molecular_density / np.dot(
        sphere.weights,
        raw_molecular,
    )

    assert population.amplitude == pytest.approx(amplitude, rel=2e-13)
    assert population.molecular_density == pytest.approx(
        molecular_density,
        abs=2e-13,
    )
    assert np.max(
        np.abs(
            population.aggregate_orientation_density
            - amplitude * raw_aggregate
        )
    ) < 2e-13
    assert np.max(
        np.abs(
            population.molecular_orientation_density
            - amplitude * raw_molecular
        )
    ) < 2e-13
    assert np.max(
        np.abs(
            population.second_moment_orientation_density
            - amplitude * raw_second
        )
    ) < 2e-12
    assert population.tail_gap == pytest.approx(-np.max(log_ratios))


@pytest.mark.parametrize(
    ("density", "message"),
    [(0.0, "molecular_density"), (np.inf, "molecular_density")],
)
def test_annealed_population_rejects_invalid_density(density, message):
    sphere = chapter6_full_sphere_quadrature(8, 16)
    with pytest.raises(ValueError, match=message):
        evaluate_chapter6_spherical_annealed_population(
            sphere,
            molecular_density=density,
            log_ratios=-np.ones(len(sphere.weights)),
        )


def test_annealed_population_rejects_nonnegative_tail_node():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    log_ratios = -np.ones(len(sphere.weights))
    log_ratios[0] = 0.0
    log_ratios[sphere.antipodal_indices[0]] = 0.0

    with pytest.raises(ValueError, match="strictly negative"):
        evaluate_chapter6_spherical_annealed_population(
            sphere,
            molecular_density=0.4,
            log_ratios=log_ratios,
        )


def test_annealed_population_rejects_nonapolar_log_ratios():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    log_ratios = -np.ones(len(sphere.weights))
    log_ratios[0] += 0.1

    with pytest.raises(ValueError, match="apolar"):
        evaluate_chapter6_spherical_annealed_population(
            sphere,
            molecular_density=0.4,
            log_ratios=log_ratios,
        )


def test_annealed_population_rejects_malformed_sphere_quadrature():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    malformed = replace(sphere, weights=2.0 * sphere.weights)

    with pytest.raises(ValueError, match="weights"):
        evaluate_chapter6_spherical_annealed_population(
            malformed,
            molecular_density=0.4,
            log_ratios=-np.ones(len(sphere.weights)),
        )
