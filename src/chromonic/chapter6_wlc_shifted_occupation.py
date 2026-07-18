"""Shifted-activity occupation bounds for the Chapter 6 WLC source."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCPropagatorState,
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_infinite import Chapter5WLCInfinitePhaseRoot
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


@dataclass(frozen=True)
class Chapter6ProjectedShiftedOccupation:
    """Finite transfer reconstruction used by the exact path comparison."""

    source: Chapter5WLCInfinitePhaseRoot
    source_maximum_degree: int
    transfer_maximum_degree: int
    field_error_bound: float
    activity_prefactor: float
    shifted_lambda_effective: float
    shifted_spectral_margin: float
    transfer_propagator: Chapter5WLCPropagatorState
    spectral_exponents: np.ndarray
    raw_occupation_modes: np.ndarray
    raw_second_length_moment: float
    diagnostic_nodes: np.ndarray
    diagnostic_values: np.ndarray
    sampled_minimum: float
    sampled_maximum: float
    molecular_density_lower_bound: float
    finite_projected_p2_cap: float
    comparison_theorem_closed: bool
    finite_projected_algebra_closed: bool
    reference_transfer_enclosed: bool
    source_specific_p2_certified: bool
    status: str


@dataclass(frozen=True)
class Chapter6ShiftedOccupationRadius:
    """Finite projected contraction radius from shifted activity."""

    source: Chapter5WLCInfinitePhaseRoot
    source_tail_linf_bound: float
    angular_excluded_scale: float
    transfer_maximum_degree: int
    maximum_low_mode_error: float
    radius_tolerance: float
    contraction_p2_threshold: float
    normalizability_radius: float
    base_occupation: Chapter6ProjectedShiftedOccupation
    base_contraction: float
    lower_low_mode_error: float
    upper_low_mode_error: float
    lower_total_field_error: float
    upper_total_field_error: float
    lower_occupation_cap: float
    upper_occupation_cap: float
    lower_contraction: float
    upper_contraction: float
    occupation_radius_lower_bound: float
    base_contractive: bool
    positive_radius: bool
    radius_limited_by_search_ceiling: bool
    finite_radius_closed: bool
    low_projection_certified: bool
    reference_transfer_enclosed: bool
    source_specific_p2_certified: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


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


def _positive_real(value: object, name: str) -> float:
    scalar = _nonnegative_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be a nonnegative even integer")
    degree = int(value)
    if degree < 0 or degree % 2:
        raise ValueError(f"{name} must be a nonnegative even integer")
    return degree


def _grid_points(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError("diagnostic_grid_points must be an integer")
    points = int(value)
    if points < 3:
        raise ValueError("diagnostic_grid_points must be at least three")
    return points


def _geometric_mass_and_second(
    exponents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ratios = np.exp(exponents)
    denominators = -np.expm1(exponents)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        masses = ratios / denominators**2
        second = ratios * (1.0 + ratios) / denominators**3
    if np.any(~np.isfinite(masses)) or np.any(~np.isfinite(second)):
        raise ValueError("shifted occupation moments must be finite")
    return masses, second


def evaluate_chapter6_projected_shifted_occupation(
    root: Chapter5WLCInfinitePhaseRoot,
    field_error_bound: float,
    transfer_maximum_degree: int,
    diagnostic_grid_points: int = 20001,
) -> Chapter6ProjectedShiftedOccupation:
    """Evaluate the adverse-shift reference occupation in a finite basis."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    error_bound = _nonnegative_real(field_error_bound, "field_error_bound")
    transfer_degree = _even_degree(
        transfer_maximum_degree,
        "transfer_maximum_degree",
    )
    point_count = _grid_points(diagnostic_grid_points)
    state = root.result.state
    source_degree = int(state.basis.maximum_degree)
    if transfer_degree < source_degree:
        raise ValueError(
            "transfer_maximum_degree must not be below the source degree"
        )

    basis = even_legendre_wlc_basis(
        transfer_degree,
        max(64, 4 * transfer_degree + 8),
    )
    field = np.zeros(len(basis.degrees) - 1)
    source_field = np.asarray(state.field_coefficients, dtype=float)
    field[: len(source_field)] = source_field
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=field,
        persistence_length=state.propagator.persistence_length,
    )
    shifted_lambda = float(root.result.lambda_effective - error_bound)
    exponents = np.asarray(
        propagator.eigenvalues - shifted_lambda,
        dtype=float,
    )
    margin = float(-np.max(exponents))
    if not math.isfinite(margin) or margin <= 0.0:
        raise ValueError("the shifted reference spectrum must be normalizable")

    masses, second = _geometric_mass_and_second(exponents)
    gaps = exponents[:, None] - exponents[None, :]
    pole_distance = np.minimum(
        np.abs(exponents[:, None]),
        np.abs(exponents[None, :]),
    )
    near = np.abs(gaps) <= np.sqrt(np.finfo(float).eps) * np.maximum(
        pole_distance,
        np.finfo(float).tiny,
    )
    divided_mass = np.empty_like(gaps)
    np.divide(
        masses[:, None] - masses[None, :],
        gaps,
        out=divided_mass,
        where=~near,
    )
    midpoint = 0.5 * (exponents[:, None] + exponents[None, :])
    _, midpoint_second = _geometric_mass_and_second(midpoint[near])
    divided_mass[near] = midpoint_second

    eigenvectors = np.asarray(propagator.eigenvectors, dtype=float)
    projections = eigenvectors[0, :]
    transformed = np.einsum(
        "ia,cij,jb->cab",
        eigenvectors,
        basis.gaunt_tensors,
        eigenvectors,
        optimize=True,
    )
    root_propagator = state.propagator
    root_exponents = np.asarray(
        root_propagator.eigenvalues - root.result.lambda_effective,
        dtype=float,
    )
    root_ratios = np.exp(root_exponents)
    root_counts = root_ratios / (-np.expm1(root_exponents))
    root_projections = root_propagator.eigenvectors[0, :]
    unscaled_aggregate_density = float(
        np.dot(root_projections**2, root_counts)
    )
    if not math.isfinite(unscaled_aggregate_density) or (
        unscaled_aggregate_density <= 0.0
    ):
        raise ValueError("the source activity prefactor could not be recovered")
    prefactor = float(
        state.aggregate_density / unscaled_aggregate_density
    )
    if not math.isfinite(prefactor) or prefactor <= 0.0:
        raise ValueError("the source activity prefactor must be positive")
    modes = prefactor * np.einsum(
        "i,j,ij,cij->c",
        projections,
        projections,
        divided_mass,
        transformed,
        optimize=True,
    )
    direct_second = float(prefactor * np.dot(projections**2, second))
    nodes = np.linspace(0.0, 1.0, point_count)
    values = np.zeros(point_count)
    for coefficient, degree in zip(modes, basis.degrees):
        legendre = np.zeros(int(degree) + 1)
        legendre[int(degree)] = 1.0
        values += (
            coefficient
            * math.sqrt(2.0 * degree + 1.0)
            * np.polynomial.legendre.legval(nodes, legendre)
        )
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    density_lower = float(state.target_molecular_density)
    cap = float(maximum / density_lower)
    identity_error = float(abs(modes[0] - direct_second))
    allowance = float(2e-10 * max(1.0, direct_second, abs(modes[0])))
    finite_closed = bool(
        identity_error <= allowance
        and direct_second > 0.0
        and density_lower > 0.0
        and maximum > 0.0
        and cap > 0.0
        and np.all(np.isfinite(modes))
        and np.all(np.isfinite(values))
    )
    comparison_closed = bool(
        error_bound >= 0.0
        and margin > 0.0
        and density_lower > 0.0
    )
    return Chapter6ProjectedShiftedOccupation(
        source=root,
        source_maximum_degree=source_degree,
        transfer_maximum_degree=transfer_degree,
        field_error_bound=error_bound,
        activity_prefactor=prefactor,
        shifted_lambda_effective=shifted_lambda,
        shifted_spectral_margin=margin,
        transfer_propagator=propagator,
        spectral_exponents=_readonly(exponents),
        raw_occupation_modes=_readonly(modes),
        raw_second_length_moment=direct_second,
        diagnostic_nodes=_readonly(nodes),
        diagnostic_values=_readonly(values),
        sampled_minimum=minimum,
        sampled_maximum=maximum,
        molecular_density_lower_bound=density_lower,
        finite_projected_p2_cap=cap,
        comparison_theorem_closed=comparison_closed,
        finite_projected_algebra_closed=finite_closed,
        reference_transfer_enclosed=False,
        source_specific_p2_certified=False,
        status=(
            "chapter6_projected_shifted_occupation_finite"
            if comparison_closed and finite_closed
            else "chapter6_projected_shifted_occupation_not_closed"
        ),
    )


def evaluate_chapter6_shifted_occupation_radius(
    root: Chapter5WLCInfinitePhaseRoot,
    source_tail_linf_bound: float,
    angular_excluded_scale: float,
    transfer_maximum_degree: int,
    maximum_low_mode_error: float,
    radius_tolerance: float = 1e-8,
) -> Chapter6ShiftedOccupationRadius:
    """Bisect the finite projected high-sector contraction radius."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    source_tail = _nonnegative_real(
        source_tail_linf_bound,
        "source_tail_linf_bound",
    )
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    maximum_error = _nonnegative_real(
        maximum_low_mode_error,
        "maximum_low_mode_error",
    )
    tolerance = _positive_real(radius_tolerance, "radius_tolerance")
    transfer_degree = _even_degree(
        transfer_maximum_degree,
        "transfer_maximum_degree",
    )
    state = root.result.state
    source_degree = int(state.basis.maximum_degree)
    if transfer_degree < source_degree:
        raise ValueError(
            "transfer_maximum_degree must not be below the source degree"
        )
    second_moment = float(state.second_length_moment)
    next_eigenvalue = float(
        -chapter6_onsager_even_eigenvalue_closed_form(source_degree + 2)
    )
    threshold = float(
        1.0 / (2.0 * excluded_scale * second_moment * next_eigenvalue)
    )
    base = evaluate_chapter6_projected_shifted_occupation(
        root,
        field_error_bound=source_tail,
        transfer_maximum_degree=transfer_degree,
    )
    base_contraction = float(base.finite_projected_p2_cap / threshold)
    zero_error_margin = float(
        root.result.lambda_effective
        - base.transfer_propagator.dominant_eigenvalue
    )
    normalizability_radius = float(max(0.0, zero_error_margin - source_tail))
    search_ceiling = float(min(maximum_error, normalizability_radius))
    if search_ceiling == normalizability_radius and search_ceiling > 0.0:
        search_ceiling = float(np.nextafter(search_ceiling, 0.0))

    lower_error = 0.0
    upper_error = 0.0
    lower_cap = float(base.finite_projected_p2_cap)
    upper_cap = lower_cap
    lower_contraction = base_contraction
    upper_contraction = base_contraction
    limited = False
    if base_contraction < 1.0 and search_ceiling > 0.0:
        ceiling = evaluate_chapter6_projected_shifted_occupation(
            root,
            field_error_bound=source_tail + search_ceiling,
            transfer_maximum_degree=transfer_degree,
        )
        ceiling_contraction = float(
            ceiling.finite_projected_p2_cap / threshold
        )
        if ceiling_contraction < 1.0:
            lower_error = search_ceiling
            upper_error = search_ceiling
            lower_cap = float(ceiling.finite_projected_p2_cap)
            upper_cap = lower_cap
            lower_contraction = ceiling_contraction
            upper_contraction = ceiling_contraction
            limited = True
        else:
            lower_error = 0.0
            upper_error = search_ceiling
            upper_cap = float(ceiling.finite_projected_p2_cap)
            upper_contraction = ceiling_contraction
            while upper_error - lower_error > tolerance:
                midpoint = 0.5 * (lower_error + upper_error)
                candidate = evaluate_chapter6_projected_shifted_occupation(
                    root,
                    field_error_bound=source_tail + midpoint,
                    transfer_maximum_degree=transfer_degree,
                )
                contraction = float(
                    candidate.finite_projected_p2_cap / threshold
                )
                if contraction < 1.0:
                    lower_error = midpoint
                    lower_cap = float(candidate.finite_projected_p2_cap)
                    lower_contraction = contraction
                else:
                    upper_error = midpoint
                    upper_cap = float(candidate.finite_projected_p2_cap)
                    upper_contraction = contraction

    diagnostics = (
        threshold,
        normalizability_radius,
        base_contraction,
        lower_error,
        upper_error,
        lower_cap,
        upper_cap,
        lower_contraction,
        upper_contraction,
    )
    base_contractive = bool(base_contraction < 1.0)
    positive_radius = bool(base_contractive and lower_error > 0.0)
    finite_closed = bool(
        base.comparison_theorem_closed
        and base.finite_projected_algebra_closed
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and upper_error >= lower_error
        and lower_error <= maximum_error
        and upper_error <= max(maximum_error, normalizability_radius)
        and (
            (not base_contractive and lower_error == upper_error == 0.0)
            or limited
            or (
                lower_contraction < 1.0
                and upper_contraction >= 1.0
                and upper_error - lower_error <= tolerance
            )
        )
    )
    return Chapter6ShiftedOccupationRadius(
        source=root,
        source_tail_linf_bound=source_tail,
        angular_excluded_scale=excluded_scale,
        transfer_maximum_degree=transfer_degree,
        maximum_low_mode_error=maximum_error,
        radius_tolerance=tolerance,
        contraction_p2_threshold=threshold,
        normalizability_radius=normalizability_radius,
        base_occupation=base,
        base_contraction=base_contraction,
        lower_low_mode_error=lower_error,
        upper_low_mode_error=upper_error,
        lower_total_field_error=float(source_tail + lower_error),
        upper_total_field_error=float(source_tail + upper_error),
        lower_occupation_cap=lower_cap,
        upper_occupation_cap=upper_cap,
        lower_contraction=lower_contraction,
        upper_contraction=upper_contraction,
        occupation_radius_lower_bound=lower_error,
        base_contractive=base_contractive,
        positive_radius=positive_radius,
        radius_limited_by_search_ceiling=limited,
        finite_radius_closed=finite_closed,
        low_projection_certified=False,
        reference_transfer_enclosed=False,
        source_specific_p2_certified=False,
        status=(
            "chapter6_shifted_occupation_radius_finite"
            if finite_closed
            else "chapter6_shifted_occupation_radius_not_closed"
        ),
    )
