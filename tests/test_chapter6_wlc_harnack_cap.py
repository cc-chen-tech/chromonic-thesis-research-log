from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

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
