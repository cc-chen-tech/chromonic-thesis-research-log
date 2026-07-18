from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scripts import check_chapter6_wlc_harnack_cap as harnack_checker

from chromonic.chapter6_wlc_harnack_cap import (
    chapter6_apolar_heat_kernel_enclosure,
    chapter6_self_consistent_field_oscillation_bound,
    chapter6_wlc_harnack_marginal_cap,
    evaluate_chapter6_wlc_harnack_schedule,
)


def _direct_apolar_heat_kernel(
    nodes: np.ndarray,
    contour_time: float,
    persistence_length: float,
    terminal_degree: int,
) -> np.ndarray:
    coefficients = np.zeros(terminal_degree + 1, dtype=float)
    degrees = np.arange(0, terminal_degree + 1, 2, dtype=int)
    diffusion_time = contour_time / (2.0 * persistence_length)
    coefficients[degrees] = (2.0 * degrees + 1.0) * np.exp(
        -diffusion_time * degrees * (degrees + 1.0)
    )
    return np.polynomial.legendre.legval(nodes, coefficients)


def test_apolar_heat_kernel_encloses_independent_dense_series() -> None:
    result = chapter6_apolar_heat_kernel_enclosure(
        contour_time=2.0,
        persistence_length=10.0,
        terminal_degree=40,
        grid_points=4097,
    )

    dense_nodes = np.linspace(0.0, 1.0, 20001)
    direct = _direct_apolar_heat_kernel(
        dense_nodes,
        contour_time=2.0,
        persistence_length=10.0,
        terminal_degree=200,
    )
    direct_minimum = float(np.min(direct))
    direct_maximum = float(np.max(direct))

    assert result.lower_bound <= direct_minimum
    assert result.upper_bound >= direct_maximum
    assert result.ratio_upper_bound >= direct_maximum / direct_minimum
    assert result.lower_bound > 0.0
    assert result.closed
    assert result.status == "chapter6_apolar_heat_kernel_enclosure_closed"


def test_apolar_heat_kernel_records_analytic_cover_terms() -> None:
    contour_time = 1.5
    persistence_length = 10.0
    terminal_degree = 40
    grid_points = 8193
    result = chapter6_apolar_heat_kernel_enclosure(
        contour_time=contour_time,
        persistence_length=persistence_length,
        terminal_degree=terminal_degree,
        grid_points=grid_points,
    )

    diffusion_time = contour_time / (2.0 * persistence_length)
    degrees = np.arange(0, terminal_degree + 1, 2, dtype=float)
    coefficients = (2.0 * degrees + 1.0) * np.exp(
        -diffusion_time * degrees * (degrees + 1.0)
    )
    derivative = float(
        np.sum(coefficients * degrees * (degrees + 1.0) / 2.0)
    )
    tail = float(
        np.exp(
            -diffusion_time * terminal_degree * (terminal_degree + 1.0)
        )
        / diffusion_time
    )
    cover = derivative / (2.0 * (grid_points - 1))

    assert result.diffusion_time == pytest.approx(diffusion_time)
    assert result.finite_derivative_bound == pytest.approx(derivative)
    assert result.spectral_tail_bound == pytest.approx(tail)
    assert result.grid_cover_error == pytest.approx(cover)
    assert result.tail_monotone
    assert result.grid_nodes.flags.writeable is False
    assert result.partial_sum_values.flags.writeable is False
    assert result.sampled_minimum == pytest.approx(
        np.min(result.partial_sum_values)
    )
    assert result.sampled_maximum == pytest.approx(
        np.max(result.partial_sum_values)
    )


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"contour_time": True}, TypeError),
        ({"contour_time": 0.0}, ValueError),
        ({"persistence_length": False}, TypeError),
        ({"persistence_length": math.inf}, ValueError),
        ({"terminal_degree": True}, TypeError),
        ({"terminal_degree": 39}, ValueError),
        ({"grid_points": False}, TypeError),
        ({"grid_points": 2}, ValueError),
    ],
)
def test_apolar_heat_kernel_rejects_invalid_inputs(
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "contour_time": 2.0,
        "persistence_length": 10.0,
        "terminal_degree": 40,
        "grid_points": 4097,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        chapter6_apolar_heat_kernel_enclosure(**arguments)


def test_apolar_heat_kernel_rejects_uncontrolled_spectral_tail() -> None:
    with pytest.raises(ValueError, match="monotone spectral tail"):
        chapter6_apolar_heat_kernel_enclosure(
            contour_time=0.01,
            persistence_length=100.0,
            terminal_degree=4,
            grid_points=4097,
        )


def test_self_consistent_field_oscillation_bound_has_exact_ranges() -> None:
    result = chapter6_self_consistent_field_oscillation_bound(
        molecular_density=2.75,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
    )

    assert result.onsager_kernel_minimum == 0.0
    assert result.onsager_kernel_maximum == 1.0
    assert result.second_legendre_minimum == -0.5
    assert result.second_legendre_maximum == 1.0
    assert result.onsager_contribution == pytest.approx(2.0 * 0.7 * 2.75)
    assert result.maier_saupe_contribution == pytest.approx(
        1.5 * 0.4 * 2.75
    )
    assert result.oscillation_upper_bound == pytest.approx(5.5)
    assert result.closed
    assert result.status == "chapter6_field_oscillation_bound_closed"


def test_self_consistent_field_oscillation_allows_zero_mean_field() -> None:
    result = chapter6_self_consistent_field_oscillation_bound(
        molecular_density=1.2,
        angular_excluded_scale=0.6,
        maier_saupe_strength=0.0,
    )

    assert result.maier_saupe_contribution == 0.0
    assert result.oscillation_upper_bound == pytest.approx(1.44)
    assert result.closed


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"molecular_density": True}, TypeError),
        ({"molecular_density": 0.0}, ValueError),
        ({"angular_excluded_scale": False}, TypeError),
        ({"angular_excluded_scale": -0.1}, ValueError),
        ({"maier_saupe_strength": True}, TypeError),
        ({"maier_saupe_strength": -0.1}, ValueError),
    ],
)
def test_self_consistent_field_oscillation_rejects_invalid_inputs(
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "molecular_density": 2.75,
        "angular_excluded_scale": 0.7,
        "maier_saupe_strength": 0.4,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        chapter6_self_consistent_field_oscillation_bound(**arguments)


def test_wlc_harnack_cap_closes_semigroup_identities() -> None:
    field = chapter6_self_consistent_field_oscillation_bound(2.75, 0.7, 0.4)
    cap = chapter6_wlc_harnack_marginal_cap(
        field_oscillation_bound=field,
        contour_time=1.5,
        persistence_length=10.0,
        terminal_degree=40,
        grid_points=8193,
    )
    expected_log_ratio = 1.5 * field.oscillation_upper_bound + math.log(
        cap.heat_kernel.ratio_upper_bound
    )

    assert cap.log_semigroup_ratio_bound == pytest.approx(expected_log_ratio)
    assert cap.semigroup_ratio_bound == pytest.approx(
        math.exp(expected_log_ratio)
    )
    assert cap.log_marginal_density_cap == pytest.approx(
        2.0 * expected_log_ratio
    )
    assert cap.marginal_density_cap == pytest.approx(
        math.exp(2.0 * expected_log_ratio)
    )
    assert cap.marginal_density_cap >= cap.semigroup_ratio_bound
    assert cap.finite_flexibility_regularized
    assert cap.closed
    assert cap.status == "chapter6_wlc_harnack_marginal_cap_closed"


def test_wlc_harnack_cap_rejects_malformed_field_bound() -> None:
    field = chapter6_self_consistent_field_oscillation_bound(2.75, 0.7, 0.4)
    with pytest.raises(TypeError, match="field_oscillation_bound"):
        chapter6_wlc_harnack_marginal_cap(
            field_oscillation_bound=object(),
            contour_time=1.5,
            persistence_length=10.0,
        )
    with pytest.raises(ValueError, match="must be closed"):
        chapter6_wlc_harnack_marginal_cap(
            field_oscillation_bound=replace(field, closed=False),
            contour_time=1.5,
            persistence_length=10.0,
        )


def test_wlc_harnack_cap_fails_before_exponential_overflow() -> None:
    field = chapter6_self_consistent_field_oscillation_bound(100.0, 2.0, 2.0)
    with pytest.raises(OverflowError, match="representable"):
        chapter6_wlc_harnack_marginal_cap(
            field_oscillation_bound=field,
            contour_time=10.0,
            persistence_length=1.0,
            terminal_degree=40,
            grid_points=4097,
        )


def test_wlc_harnack_schedule_selects_smallest_declared_cap() -> None:
    field = chapter6_self_consistent_field_oscillation_bound(2.75, 0.7, 0.4)
    result = evaluate_chapter6_wlc_harnack_schedule(
        field_oscillation_bound=field,
        persistence_length=10.0,
        contour_times=(1.5, 1.75, 2.0),
        terminal_degree=40,
        grid_points=8193,
    )
    logs = np.array(
        [candidate.log_marginal_density_cap for candidate in result.candidates]
    )

    assert len(result.candidates) == 3
    assert result.best_index == int(np.argmin(logs))
    assert result.best.contour_time == pytest.approx(
        result.contour_times[result.best_index]
    )
    assert result.best.log_marginal_density_cap == pytest.approx(np.min(logs))
    assert result.contour_times.flags.writeable is False
    assert result.closed
    assert result.status == "chapter6_wlc_harnack_schedule_closed"


@pytest.mark.parametrize(
    "contour_times",
    [
        (),
        (1.5, 1.5),
        (1.75, 1.5),
        (0.0, 1.5),
        (1.5, math.inf),
        (True, 1.5),
    ],
)
def test_wlc_harnack_schedule_rejects_invalid_candidates(
    contour_times: tuple[object, ...],
) -> None:
    field = chapter6_self_consistent_field_oscillation_bound(2.75, 0.7, 0.4)
    with pytest.raises((TypeError, ValueError)):
        evaluate_chapter6_wlc_harnack_schedule(
            field_oscillation_bound=field,
            persistence_length=10.0,
            contour_times=contour_times,
            terminal_degree=40,
            grid_points=8193,
        )


def test_wlc_harnack_best_tested_cap_grows_toward_rigid_limit() -> None:
    field = chapter6_self_consistent_field_oscillation_bound(2.75, 0.7, 0.4)
    caps = []
    for persistence_length in (2.0, 5.0, 10.0):
        result = evaluate_chapter6_wlc_harnack_schedule(
            field_oscillation_bound=field,
            persistence_length=persistence_length,
            contour_times=(1.5, 1.75, 2.0),
            terminal_degree=40,
            grid_points=8193,
        )
        caps.append(result.best.marginal_density_cap)

    assert caps[0] < caps[1] < caps[2]


def _closed_checker_row(
    maximum_degree: int = 4,
) -> harnack_checker.Chapter6WLCHarnackCapRow:
    molecular_density = 2.25
    excluded_scale = 0.7
    meanfield = 0.4
    persistence_length = 10.0
    second_moment = 8.0
    observed_cap = 7.0
    finite_margin = 0.5
    field = chapter6_self_consistent_field_oscillation_bound(
        molecular_density,
        excluded_scale,
        meanfield,
    )
    schedule = evaluate_chapter6_wlc_harnack_schedule(
        field_oscillation_bound=field,
        persistence_length=persistence_length,
        contour_times=harnack_checker.CHAPTER6_HARNACK_CONTOUR_TIMES,
        terminal_degree=harnack_checker.CHAPTER6_HARNACK_TERMINAL_DEGREE,
        grid_points=harnack_checker.CHAPTER6_HARNACK_GRID_POINTS,
    )
    ordered = harnack_checker.chapter6_ordered_marginal_tail_bound(
        maximum_degree,
        molecular_density,
        excluded_scale,
        second_moment,
        schedule.best.marginal_density_cap,
    )
    return harnack_checker.Chapter6WLCHarnackCapRow(
        maximum_degree=maximum_degree,
        molecular_density=molecular_density,
        angular_excluded_scale=excluded_scale,
        maier_saupe_strength=meanfield,
        persistence_length=persistence_length,
        second_length_moment=second_moment,
        finite_physical_margin=finite_margin,
        observed_density_cap=observed_cap,
        field_oscillation_bound=field.oscillation_upper_bound,
        best_contour_time=schedule.best.contour_time,
        candidate_count=len(schedule.candidates),
        best_index=schedule.best_index,
        heat_kernel_lower_bound=schedule.best.heat_kernel.lower_bound,
        heat_kernel_upper_bound=schedule.best.heat_kernel.upper_bound,
        heat_kernel_ratio_upper_bound=(
            schedule.best.heat_kernel.ratio_upper_bound
        ),
        log_marginal_density_cap=schedule.best.log_marginal_density_cap,
        marginal_density_cap=schedule.best.marginal_density_cap,
        cap_to_observed=(schedule.best.marginal_density_cap / observed_cap),
        exact_spectrum_tail_bound=ordered.exact_spectrum_tail_bound,
        inverse_cube_tail_bound=ordered.inverse_cube_tail_bound,
        exact_bound_to_margin=(
            ordered.exact_spectrum_tail_bound / finite_margin
        ),
        inverse_cube_bound_to_margin=(
            ordered.inverse_cube_tail_bound / finite_margin
        ),
        base_source_closed=True,
        heat_kernel_closed=schedule.best.heat_kernel.closed,
        harnack_schedule_closed=schedule.closed,
        ordered_tail_closed=ordered.closed,
        finite_flexibility_regularized=(
            schedule.best.finite_flexibility_regularized
        ),
        source_continuum_certified=False,
        marginal_cap_continuum_certified=False,
        low_block_continuum_certified=False,
        quotient_continuum_certified=False,
        continuum_coercive=False,
        status="closed",
    )


def test_harnack_checker_accepts_closed_formula_row() -> None:
    row = _closed_checker_row()
    assert harnack_checker._failed_gate(row, expected_maximum_degree=4) is None


@pytest.mark.parametrize(
    ("replacement", "gate"),
    [
        ({"field_oscillation_bound": 9.0}, "field_formula"),
        ({"heat_kernel_lower_bound": 0.0}, "heat_kernel_enclosure"),
        ({"marginal_density_cap": 2.0}, "harnack_identity"),
        ({"best_index": 0}, "schedule_selection"),
        ({"exact_spectrum_tail_bound": 2.0}, "ordered_tail_formula"),
        ({"exact_bound_to_margin": 2.0}, "ratio_identity"),
        ({"finite_flexibility_regularized": False}, "finite_flexibility"),
        ({"continuum_coercive": True}, "claim_boundary"),
    ],
)
def test_harnack_checker_fails_closed_on_corrupted_rows(
    replacement: dict[str, object],
    gate: str,
) -> None:
    row = replace(_closed_checker_row(), **replacement)
    assert harnack_checker._failed_gate(
        row,
        expected_maximum_degree=4,
    ) == gate


def test_harnack_checker_smoke_accepts_injected_row(capsys) -> None:
    def evaluator(config, initial_field):
        assert initial_field is None
        return _closed_checker_row(config.maximum_degree), np.zeros(
            config.maximum_degree // 2
        )

    assert harnack_checker.main(["--mode", "smoke"], row_evaluator=evaluator) == 0
    output = capsys.readouterr().out
    assert "finite_flexibility_regularization=CLOSED" in output
    assert "continuum_coercivity=OPEN" in output
    assert "check=passed" in output
