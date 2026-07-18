from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_harnack_cap import (
    chapter6_apolar_heat_kernel_enclosure,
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
