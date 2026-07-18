"""Finite-flexibility Harnack caps for the Chapter 6 WLC marginal."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Chapter6ApolarHeatKernelEnclosure:
    """Global interval enclosure of the free apolar WLC heat kernel."""

    contour_time: float
    persistence_length: float
    diffusion_time: float
    terminal_degree: int
    grid_points: int
    tail_monotone: bool
    spectral_tail_bound: float
    finite_derivative_bound: float
    grid_spacing: float
    grid_cover_error: float
    floating_point_allowance: float
    sampled_minimum: float
    sampled_maximum: float
    lower_bound: float
    upper_bound: float
    ratio_upper_bound: float
    grid_nodes: np.ndarray
    partial_sum_values: np.ndarray
    closed: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _integer_at_least(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an integer at least {minimum}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return result


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    degree = _integer_at_least(value, name, minimum)
    if degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def chapter6_apolar_heat_kernel_enclosure(
    contour_time: float,
    persistence_length: float,
    terminal_degree: int = 40,
    grid_points: int = 65537,
) -> Chapter6ApolarHeatKernelEnclosure:
    """Enclose the even-sphere heat kernel on the full projective interval."""

    time = _positive_real(contour_time, "contour_time")
    persistence = _positive_real(persistence_length, "persistence_length")
    terminal = _even_degree(terminal_degree, "terminal_degree")
    point_count = _integer_at_least(grid_points, "grid_points", 3)
    diffusion_time = float(time / (2.0 * persistence))
    tail_monotone = bool(diffusion_time * (2 * terminal + 1) ** 2 >= 2.0)
    if not tail_monotone:
        raise ValueError(
            "terminal_degree must place the omitted heat-kernel modes in the "
            "monotone spectral tail"
        )

    degrees = np.arange(0, terminal + 1, 2, dtype=int)
    modal_weights = (2.0 * degrees + 1.0) * np.exp(
        -diffusion_time * degrees * (degrees + 1.0)
    )
    coefficients = np.zeros(terminal + 1, dtype=float)
    coefficients[degrees] = modal_weights
    nodes = np.linspace(0.0, 1.0, point_count, dtype=float)
    partial_sum = np.polynomial.legendre.legval(nodes, coefficients)
    if np.any(~np.isfinite(partial_sum)):
        raise ValueError("apolar heat-kernel partial sum must be finite")

    derivative_bound = float(
        np.sum(modal_weights * degrees * (degrees + 1.0) / 2.0)
    )
    tail_bound = float(
        math.exp(-diffusion_time * terminal * (terminal + 1.0))
        / diffusion_time
    )
    spacing = float(1.0 / (point_count - 1))
    cover_error = float(0.5 * derivative_bound * spacing)
    sampled_minimum = float(np.min(partial_sum))
    sampled_maximum = float(np.max(partial_sum))
    absolute_sum = float(np.sum(modal_weights))
    floating_allowance = float(
        4096.0
        * np.finfo(float).eps
        * max(
            1.0,
            absolute_sum,
            abs(sampled_minimum),
            abs(sampled_maximum),
        )
    )
    lower = float(
        sampled_minimum - cover_error - tail_bound - floating_allowance
    )
    upper = float(
        sampled_maximum + cover_error + tail_bound + floating_allowance
    )
    ratio = float(upper / lower) if lower > 0.0 else float("inf")
    diagnostics = (
        diffusion_time,
        derivative_bound,
        tail_bound,
        spacing,
        cover_error,
        floating_allowance,
        sampled_minimum,
        sampled_maximum,
        lower,
        upper,
        ratio,
    )
    closed = bool(
        tail_monotone
        and all(math.isfinite(value) for value in diagnostics)
        and derivative_bound >= 0.0
        and tail_bound >= 0.0
        and cover_error >= 0.0
        and floating_allowance >= 0.0
        and lower > 0.0
        and upper >= sampled_maximum
        and ratio >= 1.0
    )
    return Chapter6ApolarHeatKernelEnclosure(
        contour_time=time,
        persistence_length=persistence,
        diffusion_time=diffusion_time,
        terminal_degree=terminal,
        grid_points=point_count,
        tail_monotone=tail_monotone,
        spectral_tail_bound=tail_bound,
        finite_derivative_bound=derivative_bound,
        grid_spacing=spacing,
        grid_cover_error=cover_error,
        floating_point_allowance=floating_allowance,
        sampled_minimum=sampled_minimum,
        sampled_maximum=sampled_maximum,
        lower_bound=lower,
        upper_bound=upper,
        ratio_upper_bound=ratio,
        grid_nodes=_readonly(nodes),
        partial_sum_values=_readonly(partial_sum),
        closed=closed,
        status=(
            "chapter6_apolar_heat_kernel_enclosure_closed"
            if closed
            else "chapter6_apolar_heat_kernel_enclosure_not_closed"
        ),
    )
