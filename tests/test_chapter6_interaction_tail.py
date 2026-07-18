from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_interaction_tail import (
    chapter6_annealed_second_moment_bound,
    chapter6_onsager_weighted_tail_bound,
    evaluate_chapter6_interaction_tail_diagnostic,
    evaluate_chapter6_positive_block_completion,
)
from chromonic.chapter6_continuum_fredholm import (
    evaluate_chapter6_fredholm_factorization,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker


@pytest.fixture(scope="module")
def degree_four_factorization():
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[0]
    _, source, _ = raw_checker._solve_authoritative_source(config)
    raw = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
    )
    generalized = evaluate_chapter6_spherical_wlc_generalized_stability(raw)
    return evaluate_chapter6_fredholm_factorization(generalized)


def test_onsager_weighted_tail_encloses_exact_recurrence_sum():
    result = chapter6_onsager_weighted_tail_bound(
        12,
        terminal_degree=400,
    )
    direct = sum(
        (2 * degree + 1)
        * -chapter6_onsager_even_eigenvalue_closed_form(degree)
        for degree in range(14, 402, 2)
    )

    assert result.maximum_degree == 12
    assert result.terminal_degree == 400
    assert result.partial_weighted_tail == pytest.approx(direct, rel=2e-14)
    assert direct < result.recurrence_tail_upper_bound
    assert (
        result.recurrence_tail_upper_bound
        <= result.universal_tail_upper_bound
    )
    assert result.universal_tail_upper_bound == pytest.approx(
        1.0 / 12.0 + 1.0 / 576.0
    )
    assert result.closed
    assert result.status == "chapter6_onsager_weighted_tail_bound_closed"
    assert not result.degrees.flags.writeable
    assert not result.eigenvalues.flags.writeable
    assert not result.weighted_terms.flags.writeable


def test_onsager_even_spectrum_obeys_inverse_cube_envelope():
    for degree in range(4, 202, 2):
        magnitude = -chapter6_onsager_even_eigenvalue_closed_form(degree)
        assert 0.0 < magnitude <= degree**-3


@pytest.mark.parametrize(
    ("maximum_degree", "terminal_degree", "error"),
    [
        (True, 400, TypeError),
        (3, 400, ValueError),
        (0, 400, ValueError),
        (12, True, TypeError),
        (12, 399, ValueError),
        (12, 12, ValueError),
        (12, 10, ValueError),
    ],
)
def test_onsager_weighted_tail_rejects_invalid_degrees(
    maximum_degree,
    terminal_degree,
    error,
):
    with pytest.raises(error):
        chapter6_onsager_weighted_tail_bound(
            maximum_degree,
            terminal_degree=terminal_degree,
        )


def test_annealed_second_moment_bound_dominates_positive_spectral_mixture():
    ratios = np.array([0.2, 0.5, 0.8])
    weights = np.array([0.3, 0.4, 0.7])
    molecular_density = float(
        np.sum(weights * ratios / (1.0 - ratios) ** 2)
    )
    second_length_moment = float(
        np.sum(
            weights
            * ratios
            * (1.0 + ratios)
            / (1.0 - ratios) ** 3
        )
    )

    result = chapter6_annealed_second_moment_bound(
        molecular_density,
        math.log(float(np.max(ratios))),
    )

    assert result.dominant_ratio == pytest.approx(0.8)
    assert second_length_moment <= result.second_length_moment_upper_bound
    assert result.second_length_moment_upper_bound == pytest.approx(
        molecular_density * 1.8 / 0.2
    )
    assert result.status == "chapter6_annealed_second_moment_bound_closed"


@pytest.mark.parametrize(
    ("density", "tail_exponent", "error"),
    [
        (True, -0.2, TypeError),
        (0.0, -0.2, ValueError),
        (-1.0, -0.2, ValueError),
        (np.nan, -0.2, ValueError),
        (1.0, True, TypeError),
        (1.0, 0.0, ValueError),
        (1.0, 0.1, ValueError),
        (1.0, np.nan, ValueError),
        (1.0, np.inf, ValueError),
    ],
)
def test_annealed_second_moment_bound_rejects_invalid_inputs(
    density,
    tail_exponent,
    error,
):
    with pytest.raises(error):
        chapter6_annealed_second_moment_bound(density, tail_exponent)


def test_positive_block_completion_bounds_extremal_positive_block():
    low = 0.3
    high = 0.2
    positive_block = np.array(
        [
            [low, math.sqrt(low * high)],
            [math.sqrt(low * high), high],
        ]
    )

    result = evaluate_chapter6_positive_block_completion(
        molecular_density=2.5,
        low_sector_upper_bound=low,
        high_sector_upper_bound=high,
    )

    assert np.max(np.linalg.eigvalsh(positive_block)) == pytest.approx(0.5)
    assert result.total_spectral_upper_bound == pytest.approx(0.5)
    assert result.lower_curvature_ratio == pytest.approx(0.5)
    assert result.lower_curvature == pytest.approx(1.25)
    assert result.algebraically_coercive
    assert result.status == "chapter6_block_completion_algebraically_coercive"


@pytest.mark.parametrize(
    ("low", "high", "expected_lower"),
    [(0.6, 0.4, 0.0), (0.7, 0.5, -0.2)],
)
def test_positive_block_completion_fails_closed_at_or_above_one(
    low,
    high,
    expected_lower,
):
    result = evaluate_chapter6_positive_block_completion(2.0, low, high)

    assert result.lower_curvature_ratio == pytest.approx(expected_lower)
    assert not result.algebraically_coercive
    assert result.status == "chapter6_block_completion_not_coercive"


@pytest.mark.parametrize(
    ("density", "low", "high", "error"),
    [
        (True, 0.2, 0.3, TypeError),
        (0.0, 0.2, 0.3, ValueError),
        (np.nan, 0.2, 0.3, ValueError),
        (1.0, True, 0.3, TypeError),
        (1.0, -0.1, 0.3, ValueError),
        (1.0, np.inf, 0.3, ValueError),
        (1.0, 0.2, True, TypeError),
        (1.0, 0.2, -0.1, ValueError),
        (1.0, 0.2, np.nan, ValueError),
    ],
)
def test_positive_block_completion_rejects_invalid_inputs(
    density,
    low,
    high,
    error,
):
    with pytest.raises(error):
        evaluate_chapter6_positive_block_completion(density, low, high)


def test_interaction_tail_diagnostic_preserves_finite_source_boundary(
    degree_four_factorization,
):
    result = evaluate_chapter6_interaction_tail_diagnostic(
        degree_four_factorization,
        terminal_degree=400,
    )

    assert result.observed_second_length_moment > 0.0
    assert (
        result.observed_second_length_moment
        <= result.annealed_moment_bound.second_length_moment_upper_bound
    )
    assert result.observed_moment_tail_bound > 0.0
    assert (
        result.scalar_envelope_tail_bound
        >= result.observed_moment_tail_bound
    )
    assert result.finite_physical_margin == pytest.approx(
        degree_four_factorization.finite_physical_ratio
    )
    assert result.observed_bound_to_margin > 1.0
    assert result.envelope_bound_to_margin > result.observed_bound_to_margin
    assert result.first_even_envelope_cutoff > result.onsager_tail.maximum_degree
    assert result.first_even_envelope_cutoff % 2 == 0
    assert not result.low_block_continuum_certified
    assert not result.source_continuum_certified
    assert not result.quotient_continuum_certified
    assert not result.continuum_coercive
    assert result.status == "chapter6_interaction_tail_finite_source_diagnostic"


def _replace_factorization_population(factorization, **changes):
    generalized = factorization.source
    axisymmetric = generalized.source
    reduced = axisymmetric.reduced_hessian
    phase = reduced.source
    state = phase.state
    population = replace(state.population, **changes)
    changed_state = replace(state, population=population)
    changed_phase = replace(phase, state=changed_state)
    changed_reduced = replace(reduced, source=changed_phase)
    changed_axisymmetric = replace(axisymmetric, reduced_hessian=changed_reduced)
    changed_generalized = replace(generalized, source=changed_axisymmetric)
    return replace(factorization, source=changed_generalized)


def test_interaction_tail_diagnostic_rejects_open_or_inconsistent_sources(
    degree_four_factorization,
):
    with pytest.raises(ValueError, match="closed"):
        evaluate_chapter6_interaction_tail_diagnostic(
            replace(degree_four_factorization, closed=False),
            terminal_degree=400,
        )

    with pytest.raises(ValueError, match="tail exponent"):
        evaluate_chapter6_interaction_tail_diagnostic(
            _replace_factorization_population(
                degree_four_factorization,
                tail_exponent=0.0,
            ),
            terminal_degree=400,
        )

    with pytest.raises(ValueError, match="second length moment"):
        evaluate_chapter6_interaction_tail_diagnostic(
            _replace_factorization_population(
                degree_four_factorization,
                second_length_moment=1e9,
            ),
            terminal_degree=400,
        )
