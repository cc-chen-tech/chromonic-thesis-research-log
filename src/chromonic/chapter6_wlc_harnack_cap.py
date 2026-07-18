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


@dataclass(frozen=True)
class Chapter6SelfConsistentFieldOscillationBound:
    """Source-independent oscillation bound for the unified WLC field."""

    molecular_density: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    onsager_kernel_minimum: float
    onsager_kernel_maximum: float
    second_legendre_minimum: float
    second_legendre_maximum: float
    onsager_contribution: float
    maier_saupe_contribution: float
    oscillation_upper_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCHarnackMarginalCap:
    """Semigroup Harnack cap for the exact positive WLC marginal."""

    field_oscillation_bound: Chapter6SelfConsistentFieldOscillationBound
    heat_kernel: Chapter6ApolarHeatKernelEnclosure
    contour_time: float
    persistence_length: float
    log_semigroup_ratio_bound: float
    semigroup_ratio_bound: float
    log_marginal_density_cap: float
    marginal_density_cap: float
    finite_flexibility_regularized: bool
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCHarnackSchedule:
    """Best Harnack cap over a finite, explicitly declared time schedule."""

    field_oscillation_bound: Chapter6SelfConsistentFieldOscillationBound
    persistence_length: float
    contour_times: np.ndarray
    candidates: tuple[Chapter6WLCHarnackMarginalCap, ...]
    best_index: int
    best: Chapter6WLCHarnackMarginalCap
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


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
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


def chapter6_self_consistent_field_oscillation_bound(
    molecular_density: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
) -> Chapter6SelfConsistentFieldOscillationBound:
    """Bound field oscillation using the exact interaction-kernel ranges."""

    density = _positive_real(molecular_density, "molecular_density")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    meanfield = _nonnegative_real(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    onsager_minimum = 0.0
    onsager_maximum = 1.0
    legendre_minimum = -0.5
    legendre_maximum = 1.0
    onsager_contribution = float(
        2.0
        * excluded_scale
        * density
        * (onsager_maximum - onsager_minimum)
    )
    meanfield_contribution = float(
        meanfield
        * density
        * (legendre_maximum - legendre_minimum)
    )
    oscillation = float(onsager_contribution + meanfield_contribution)
    closed = bool(
        all(
            math.isfinite(value) and value >= 0.0
            for value in (
                onsager_contribution,
                meanfield_contribution,
                oscillation,
            )
        )
        and oscillation > 0.0
    )
    if not closed:
        raise ValueError("self-consistent field oscillation bound must be finite")
    return Chapter6SelfConsistentFieldOscillationBound(
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        maier_saupe_strength=meanfield,
        onsager_kernel_minimum=onsager_minimum,
        onsager_kernel_maximum=onsager_maximum,
        second_legendre_minimum=legendre_minimum,
        second_legendre_maximum=legendre_maximum,
        onsager_contribution=onsager_contribution,
        maier_saupe_contribution=meanfield_contribution,
        oscillation_upper_bound=oscillation,
        closed=closed,
        status="chapter6_field_oscillation_bound_closed",
    )


def chapter6_wlc_harnack_marginal_cap(
    field_oscillation_bound: Chapter6SelfConsistentFieldOscillationBound,
    contour_time: float,
    persistence_length: float,
    terminal_degree: int = 40,
    grid_points: int = 65537,
) -> Chapter6WLCHarnackMarginalCap:
    """Apply the WLC bridge Harnack theorem at one declared mixing time."""

    if not isinstance(
        field_oscillation_bound,
        Chapter6SelfConsistentFieldOscillationBound,
    ):
        raise TypeError(
            "field_oscillation_bound must be a "
            "Chapter6SelfConsistentFieldOscillationBound"
        )
    field = field_oscillation_bound
    if not field.closed:
        raise ValueError("field_oscillation_bound must be closed")
    expected_oscillation = float(
        field.onsager_contribution + field.maier_saupe_contribution
    )
    field_allowance = float(
        256.0
        * np.finfo(float).eps
        * max(1.0, abs(expected_oscillation), abs(field.oscillation_upper_bound))
    )
    if (
        not math.isfinite(field.oscillation_upper_bound)
        or field.oscillation_upper_bound <= 0.0
        or abs(field.oscillation_upper_bound - expected_oscillation)
        > field_allowance
    ):
        raise ValueError("field_oscillation_bound formula must close")

    heat_kernel = chapter6_apolar_heat_kernel_enclosure(
        contour_time=contour_time,
        persistence_length=persistence_length,
        terminal_degree=terminal_degree,
        grid_points=grid_points,
    )
    if not heat_kernel.closed:
        raise ValueError("apolar heat-kernel enclosure must be closed")
    time = heat_kernel.contour_time
    persistence = heat_kernel.persistence_length
    log_semigroup_ratio = float(
        time * field.oscillation_upper_bound
        + math.log(heat_kernel.ratio_upper_bound)
    )
    log_density_cap = float(2.0 * log_semigroup_ratio)
    largest_log = float(math.log(np.finfo(float).max))
    if (
        not math.isfinite(log_semigroup_ratio)
        or not math.isfinite(log_density_cap)
        or log_semigroup_ratio > largest_log
        or log_density_cap > largest_log
    ):
        raise OverflowError("WLC Harnack cap is not representable in binary64")
    semigroup_ratio = float(math.exp(log_semigroup_ratio))
    density_cap = float(math.exp(log_density_cap))
    regularized = bool(
        math.isfinite(persistence)
        and persistence > 0.0
        and heat_kernel.closed
        and math.isfinite(density_cap)
        and density_cap >= 1.0
    )
    closed = bool(
        regularized
        and math.isfinite(semigroup_ratio)
        and semigroup_ratio >= 1.0
        and density_cap + field_allowance >= semigroup_ratio
    )
    return Chapter6WLCHarnackMarginalCap(
        field_oscillation_bound=field,
        heat_kernel=heat_kernel,
        contour_time=time,
        persistence_length=persistence,
        log_semigroup_ratio_bound=log_semigroup_ratio,
        semigroup_ratio_bound=semigroup_ratio,
        log_marginal_density_cap=log_density_cap,
        marginal_density_cap=density_cap,
        finite_flexibility_regularized=regularized,
        closed=closed,
        status=(
            "chapter6_wlc_harnack_marginal_cap_closed"
            if closed
            else "chapter6_wlc_harnack_marginal_cap_not_closed"
        ),
    )


def evaluate_chapter6_wlc_harnack_schedule(
    field_oscillation_bound: Chapter6SelfConsistentFieldOscillationBound,
    persistence_length: float,
    contour_times: object,
    terminal_degree: int = 40,
    grid_points: int = 65537,
) -> Chapter6WLCHarnackSchedule:
    """Select the strongest proved cap from a finite candidate-time list."""

    if isinstance(contour_times, (str, bytes)):
        raise TypeError("contour_times must be a finite sequence")
    try:
        raw_times = tuple(contour_times)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("contour_times must be a finite sequence") from error
    if not raw_times:
        raise ValueError("contour_times must not be empty")
    times = np.array(
        [_positive_real(value, "contour_times entry") for value in raw_times],
        dtype=float,
    )
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("contour_times must be strictly increasing and unique")
    persistence = _positive_real(persistence_length, "persistence_length")
    candidates = tuple(
        chapter6_wlc_harnack_marginal_cap(
            field_oscillation_bound=field_oscillation_bound,
            contour_time=float(time),
            persistence_length=persistence,
            terminal_degree=terminal_degree,
            grid_points=grid_points,
        )
        for time in times
    )
    if not all(candidate.closed for candidate in candidates):
        raise ValueError("every Harnack schedule candidate must close")
    logarithmic_caps = np.array(
        [candidate.log_marginal_density_cap for candidate in candidates],
        dtype=float,
    )
    if np.any(~np.isfinite(logarithmic_caps)):
        raise ValueError("Harnack schedule caps must be finite")
    best_index = int(np.argmin(logarithmic_caps))
    best = candidates[best_index]
    closed = bool(
        len(candidates) == len(times)
        and 0 <= best_index < len(candidates)
        and best.closed
        and best.log_marginal_density_cap == float(np.min(logarithmic_caps))
    )
    return Chapter6WLCHarnackSchedule(
        field_oscillation_bound=field_oscillation_bound,
        persistence_length=persistence,
        contour_times=_readonly(times),
        candidates=candidates,
        best_index=best_index,
        best=best,
        closed=closed,
        status=(
            "chapter6_wlc_harnack_schedule_closed"
            if closed
            else "chapter6_wlc_harnack_schedule_not_closed"
        ),
    )
