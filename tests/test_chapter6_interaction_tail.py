from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_interaction_tail import (
    chapter6_annealed_second_moment_bound,
    chapter6_onsager_weighted_tail_bound,
    evaluate_chapter6_high_mode_generator_embedding,
    evaluate_chapter6_interaction_tail_diagnostic,
    evaluate_chapter6_positive_block_completion,
)
from chromonic.chapter5_wlc import even_legendre_wlc_basis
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
from scripts import check_chapter6_interaction_tail as tail_checker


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


def test_onsager_analytic_remainder_encloses_a_longer_exact_tail():
    result = chapter6_onsager_weighted_tail_bound(
        12,
        terminal_degree=100,
    )
    longer_exact_tail = sum(
        (2 * degree + 1)
        * -chapter6_onsager_even_eigenvalue_closed_form(degree)
        for degree in range(14, 10002, 2)
    )

    assert longer_exact_tail < result.recurrence_tail_upper_bound


def test_high_mode_generator_embedding_splits_p8_l60_and_continuum_tail():
    density = 2.75
    excluded = 0.7
    result = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=density,
        angular_excluded_scale=excluded,
        low_maximum_degree=6,
        finite_maximum_degree=60,
        terminal_degree=400,
    )
    direct_finite = sum(
        (2 * degree + 1)
        * -chapter6_onsager_even_eigenvalue_closed_form(degree)
        for degree in range(8, 62, 2)
    )
    prefactor = 2.0 * excluded * density

    assert result.finite_weighted_sum == pytest.approx(
        direct_finite,
        rel=2e-14,
    )
    assert result.finite_embedding_squared_upper >= prefactor * direct_finite
    assert (
        result.continuum_embedding_squared_upper
        >= prefactor
        * result.continuum_tail.recurrence_tail_upper_bound
    )
    assert result.total_embedding_squared_upper >= (
        result.finite_embedding_squared_upper
        + result.continuum_embedding_squared_upper
    )
    assert (
        result.total_embedding_squared_upper
        <= prefactor * result.all_high_tail.universal_tail_upper_bound
    )
    assert result.total_embedding_upper == pytest.approx(
        math.sqrt(result.total_embedding_squared_upper)
    )
    assert result.closed


def test_high_mode_generator_embedding_bounds_live_l60_gaunt_combinations():
    basis = even_legendre_wlc_basis(60, quadrature_points=256)
    result = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=2.75,
        angular_excluded_scale=0.7,
        low_maximum_degree=6,
        finite_maximum_degree=60,
        terminal_degree=400,
    )
    degrees = basis.degrees[4:]
    weights = np.asarray(
        [
            2.0
            * result.angular_excluded_scale
            * result.molecular_density
            * -chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ]
    )
    directions = (
        np.eye(len(degrees))[0],
        np.ones(len(degrees)) / math.sqrt(len(degrees)),
        np.asarray(
            [(-1.0) ** index * (index + 1) for index in range(len(degrees))]
        ),
    )
    directions = tuple(
        direction / np.linalg.norm(direction) for direction in directions
    )

    for direction in directions:
        generator_shift = -sum(
            coefficient * math.sqrt(weight) * basis.gaunt_tensors[index + 4]
            for index, (coefficient, weight) in enumerate(
                zip(direction, weights)
            )
        )
        assert np.linalg.norm(generator_shift, ord=2) <= (
            result.finite_embedding_upper * (1.0 + 2e-11)
        )


@pytest.mark.parametrize(
    ("density", "excluded", "low_degree", "finite_degree", "terminal", "error"),
    [
        (True, 0.7, 6, 60, 400, TypeError),
        (0.0, 0.7, 6, 60, 400, ValueError),
        (2.75, True, 6, 60, 400, TypeError),
        (2.75, 0.0, 6, 60, 400, ValueError),
        (2.75, 0.7, 5, 60, 400, ValueError),
        (2.75, 0.7, 6, 59, 400, ValueError),
        (2.75, 0.7, 6, 6, 400, ValueError),
        (2.75, 0.7, 6, 60, 60, ValueError),
    ],
)
def test_high_mode_generator_embedding_rejects_invalid_controls(
    density,
    excluded,
    low_degree,
    finite_degree,
    terminal,
    error,
):
    with pytest.raises(error):
        evaluate_chapter6_high_mode_generator_embedding(
            molecular_density=density,
            angular_excluded_scale=excluded,
            low_maximum_degree=low_degree,
            finite_maximum_degree=finite_degree,
            terminal_degree=terminal,
        )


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


def _closed_checker_row(
    config,
    *,
    angular_excluded_scale=0.4,
    finite_margin=0.6,
    **changes,
):
    maximum_degree = int(config.maximum_degree)
    terminal_degree = 400
    molecular_density = 2.75
    tail_exponent = math.log(0.5)
    observed_second = 5.0
    tail = chapter6_onsager_weighted_tail_bound(
        maximum_degree,
        terminal_degree=terminal_degree,
    )
    moment = chapter6_annealed_second_moment_bound(
        molecular_density,
        tail_exponent,
    )
    interaction_scale = 2.0 * angular_excluded_scale * molecular_density
    observed_bound = (
        interaction_scale
        * observed_second
        * tail.recurrence_tail_upper_bound
    )
    envelope_bound = (
        interaction_scale
        * moment.second_length_moment_upper_bound
        * tail.recurrence_tail_upper_bound
    )
    envelope_prefactor = (
        interaction_scale * moment.second_length_moment_upper_bound
    )
    first_even_cutoff = 2
    while envelope_prefactor * (
        1.0 / first_even_cutoff + 1.0 / (4.0 * first_even_cutoff**2)
    ) >= finite_margin:
        first_even_cutoff += 2
    row = tail_checker.Chapter6InteractionTailRow(
        maximum_degree=maximum_degree,
        tail_terminal_degree=terminal_degree,
        molecular_density=molecular_density,
        tail_exponent=tail_exponent,
        dominant_ratio=moment.dominant_ratio,
        angular_excluded_scale=angular_excluded_scale,
        interaction_scale=interaction_scale,
        observed_second_length_moment=observed_second,
        bounded_second_length_moment=(
            moment.second_length_moment_upper_bound
        ),
        recurrence_weighted_tail=tail.recurrence_tail_upper_bound,
        universal_weighted_tail=tail.universal_tail_upper_bound,
        observed_interaction_tail_bound=observed_bound,
        envelope_interaction_tail_bound=envelope_bound,
        finite_physical_margin=finite_margin,
        observed_bound_to_margin=observed_bound / finite_margin,
        envelope_bound_to_margin=envelope_bound / finite_margin,
        first_even_envelope_cutoff=first_even_cutoff,
        phase_closed=True,
        factorization_closed=True,
        tail_closed=True,
        moment_envelope=True,
        finite_source_only=True,
        low_block_continuum_certified=False,
        source_continuum_certified=False,
        quotient_continuum_certified=False,
        continuum_coercive=False,
        status="closed",
    )
    return replace(row, **changes)


def test_interaction_tail_checker_binds_smoke_and_full_schedules(capsys):
    smoke_degrees = []

    def smoke_evaluator(config, initial_field):
        smoke_degrees.append(config.maximum_degree)
        return _closed_checker_row(config), np.zeros(config.maximum_degree // 2)

    assert tail_checker.main(
        ["--mode", "smoke"],
        row_evaluator=smoke_evaluator,
    ) == 0
    assert smoke_degrees == [4]
    smoke_output = capsys.readouterr().out
    assert "complete_refinement=SKIPPED/NOT RUN" in smoke_output
    assert (
        "universal_tail_verdict=INSUFFICIENT_AT_TESTED_CUTOFF"
        in smoke_output
    )
    assert (
        "continuum_coercivity=OPEN/LOW-BLOCK AND SOURCE ENCLOSURE NOT SUPPLIED"
        in smoke_output
    )

    full_degrees = []

    def full_evaluator(config, initial_field):
        full_degrees.append(config.maximum_degree)
        return _closed_checker_row(config), np.zeros(config.maximum_degree // 2)

    assert tail_checker.main(
        ["--mode", "full"],
        row_evaluator=full_evaluator,
    ) == 0
    assert full_degrees == [4, 8, 12]
    full_output = capsys.readouterr().out
    assert "universal_tail_verdict=INSUFFICIENT_AT_TESTED_CUTOFF" in full_output
    assert "check=passed: Chapter 6 interaction tail diagnostic closed" in full_output


def test_interaction_tail_checker_reports_sufficient_finite_source_verdict(
    capsys,
):
    assert tail_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda config, initial: (
            _closed_checker_row(config, angular_excluded_scale=1e-3),
            np.zeros(config.maximum_degree // 2),
        ),
    ) == 0
    output = capsys.readouterr().out
    assert (
        "universal_tail_verdict="
        "SUFFICIENT_FINITE_SOURCE_TAIL_AT_TESTED_CUTOFF"
        in output
    )
    assert (
        "continuum_coercivity=OPEN/LOW-BLOCK AND SOURCE ENCLOSURE NOT SUPPLIED"
        in output
    )


@pytest.mark.parametrize(
    ("changes", "failed_gate"),
    [
        ({"molecular_density": np.nan}, "row_finite"),
        ({"maximum_degree": 3}, "tail_closed"),
        ({"tail_terminal_degree": 399}, "tail_closed"),
        ({"phase_closed": False}, "phase_closed"),
        ({"factorization_closed": False}, "factorization_closed"),
        ({"tail_closed": False}, "tail_closed"),
        ({"moment_envelope": False}, "moment_envelope"),
        ({"finite_physical_margin": 0.0}, "finite_physical_margin"),
        ({"finite_source_only": False}, "finite_source_only"),
        ({"continuum_coercive": True}, "finite_source_only"),
        ({"low_block_continuum_certified": True}, "finite_source_only"),
        ({"source_continuum_certified": True}, "finite_source_only"),
        ({"quotient_continuum_certified": True}, "finite_source_only"),
    ],
)
def test_interaction_tail_checker_fails_closed_on_row_gate(
    changes,
    failed_gate,
    capsys,
):
    assert tail_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda config, initial: (
            _closed_checker_row(config, **changes),
            np.zeros(config.maximum_degree // 2),
        ),
    ) == 1
    assert f"first_failed_gate={failed_gate}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("mutator", "failed_gate"),
    [
        (
            lambda row: replace(
                row,
                recurrence_weighted_tail=0.9 * row.recurrence_weighted_tail,
            ),
            "tail_closed",
        ),
        (
            lambda row: replace(
                row,
                universal_weighted_tail=0.9 * row.universal_weighted_tail,
            ),
            "tail_closed",
        ),
        (
            lambda row: replace(row, tail_exponent=0.9 * row.tail_exponent),
            "moment_envelope",
        ),
        (
            lambda row: replace(
                row,
                dominant_ratio=0.9 * row.dominant_ratio,
            ),
            "moment_envelope",
        ),
        (
            lambda row: replace(
                row,
                bounded_second_length_moment=(
                    0.9 * row.bounded_second_length_moment
                ),
            ),
            "moment_envelope",
        ),
        (
            lambda row: replace(
                row,
                observed_second_length_moment=(
                    0.9 * row.observed_second_length_moment
                ),
            ),
            "finite_physical_margin",
        ),
        (
            lambda row: replace(
                row,
                interaction_scale=0.9 * row.interaction_scale,
            ),
            "finite_physical_margin",
        ),
        (
            lambda row: replace(
                row,
                first_even_envelope_cutoff=(
                    row.first_even_envelope_cutoff + 2
                ),
            ),
            "finite_physical_margin",
        ),
    ],
)
def test_interaction_tail_checker_recomputes_row_formulas(
    mutator,
    failed_gate,
    capsys,
):
    assert tail_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda config, initial: (
            mutator(_closed_checker_row(config)),
            np.zeros(config.maximum_degree // 2),
        ),
    ) == 1
    assert f"first_failed_gate={failed_gate}" in capsys.readouterr().out


def test_interaction_tail_checker_fails_closed_on_source_exception(capsys):
    def failing_evaluator(config, initial_field):
        raise np.linalg.LinAlgError("injected source failure")

    assert tail_checker.main(
        ["--mode", "smoke"],
        row_evaluator=failing_evaluator,
    ) == 1
    output = capsys.readouterr().out
    assert "source_error=LinAlgError" in output
    assert "first_failed_gate=authoritative_source" in output
