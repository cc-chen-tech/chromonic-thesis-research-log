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
