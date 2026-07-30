"""Retained low-mode fixed-density response blocks for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfinitePhaseRoot,
    evaluate_chapter5_wlc_infinite_phase_residual,
)
from chromonic.chapter6_wlc_source_contraction import (
    chapter6_fixed_density_schur_complement,
)


@dataclass(frozen=True)
class Chapter5WLCRestrictedSusceptibilityBlock:
    """Finite-center low response with higher source modes held fixed."""

    source: Chapter5WLCInfinitePhaseRoot
    source_maximum_degree: int
    retained_maximum_degree: int
    retained_mode_count: int
    beta_stacking_energy: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    jacobian_steps: np.ndarray
    root_max_abs_residual: float
    interaction_weights: np.ndarray
    full_jacobians: tuple[np.ndarray, ...]
    reduced_jacobians: tuple[np.ndarray, ...]
    whitened_responses: tuple[np.ndarray, ...]
    mass_slopes: np.ndarray
    symmetry_errors: np.ndarray
    minimum_response_eigenvalues: np.ndarray
    response_norms: np.ndarray
    maximum_symmetry_error: float
    minimum_response_eigenvalue: float
    step_spread_allowance: float
    arithmetic_allowance: float
    response_norm_upper_bound: float
    center_response_contractive: bool
    finite_block_closed: bool
    finite_low_block_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _readonly(values: object) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _retained_degree(value: object, source_maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError("retained_maximum_degree must be an even integer")
    retained = int(value)
    if retained < 2 or retained % 2 or retained > source_maximum:
        raise ValueError(
            "retained_maximum_degree must be even and inside the source basis"
        )
    return retained


def _step_schedule(values: object) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise TypeError("jacobian_steps must be a finite real sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "jacobian_steps must be a finite real sequence"
        ) from error
    if len(raw) < 2:
        raise ValueError("jacobian_steps must contain at least two values")
    steps = np.asarray(
        [_positive_real(value, "jacobian step") for value in raw],
        dtype=float,
    )
    if np.any(np.diff(steps) >= 0.0):
        raise ValueError("jacobian_steps must be strictly decreasing")
    return steps


def evaluate_chapter5_wlc_restricted_susceptibility_block(
    root: Chapter5WLCInfinitePhaseRoot,
    *,
    retained_maximum_degree: int,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
    jacobian_steps: object = (3e-6, 1e-6, 3e-7),
) -> Chapter5WLCRestrictedSusceptibilityBlock:
    """Evaluate only the retained low rows and columns of the mass Schur block."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    state = root.result.state
    source_maximum = int(state.basis.maximum_degree)
    retained = _retained_degree(retained_maximum_degree, source_maximum)
    stacking = _finite_real(beta_stacking_energy, "beta_stacking_energy")
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    meanfield = _nonnegative_real(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    steps = _step_schedule(jacobian_steps)

    field = np.asarray(state.field_coefficients, dtype=float)
    source_mode_count = len(field)
    retained_count = retained // 2
    if source_mode_count != source_maximum // 2:
        raise ValueError("source field does not span its even Legendre basis")
    vector = np.concatenate([field, [float(root.result.lambda_effective)]])
    selected = np.concatenate(
        [np.arange(retained_count, dtype=int), [source_mode_count]]
    )
    density = _positive_real(
        state.target_molecular_density,
        "target molecular density",
    )
    persistence = _positive_real(
        state.propagator.persistence_length,
        "persistence_length",
    )

    def evaluate(candidate: np.ndarray) -> np.ndarray:
        return evaluate_chapter5_wlc_infinite_phase_residual(
            basis=state.basis,
            molecular_density=density,
            field_coefficients=candidate[:-1],
            lambda_effective=float(candidate[-1]),
            beta=1.0,
            stacking_energy=stacking,
            excluded_volume_scale=excluded,
            persistence_length=persistence,
            maier_saupe_strength=meanfield,
        ).residual_vector

    center_residual = np.asarray(evaluate(vector), dtype=float)
    root_residual = float(np.max(np.abs(center_residual)))
    weights = np.asarray(
        -2.0
        * excluded
        * density
        * state.basis.onsager_eigenvalues[1 : retained_count + 1],
        dtype=float,
    )
    if len(weights):
        weights[0] += meanfield * density / 5.0
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("retained interaction weights must be positive")
    square_roots = np.sqrt(weights)
    identity = np.eye(len(vector))
    retained_identity = np.eye(retained_count)

    full_jacobians = []
    reduced_jacobians = []
    whitened_responses = []
    mass_slopes = []
    symmetry_errors = []
    minimum_eigenvalues = []
    response_norms = []
    for step in steps:
        jacobian = np.column_stack(
            [
                (
                    evaluate(vector + step * identity[index])[selected]
                    - evaluate(vector - step * identity[index])[selected]
                )
                / (2.0 * step)
                for index in selected
            ]
        )
        reduced = chapter6_fixed_density_schur_complement(jacobian)
        response = retained_identity - reduced
        whitened = (
            response / square_roots[:, None] * square_roots[None, :]
        )
        symmetry = float(np.linalg.norm(whitened - whitened.T, ord=2))
        symmetric = 0.5 * (whitened + whitened.T)
        eigenvalues = np.linalg.eigvalsh(symmetric)
        full_jacobians.append(_readonly(jacobian))
        reduced_jacobians.append(_readonly(reduced))
        whitened_responses.append(_readonly(whitened))
        mass_slopes.append(float(jacobian[-1, -1]))
        symmetry_errors.append(symmetry)
        minimum_eigenvalues.append(float(eigenvalues[0]))
        response_norms.append(float(np.max(np.abs(eigenvalues))))

    mass_values = np.asarray(mass_slopes, dtype=float)
    symmetry_values = np.asarray(symmetry_errors, dtype=float)
    minimum_values = np.asarray(minimum_eigenvalues, dtype=float)
    norm_values = np.asarray(response_norms, dtype=float)
    spread = float(np.max(norm_values) - np.min(norm_values))
    arithmetic = float(
        4096.0
        * np.finfo(float).eps
        * max(
            1.0,
            root_residual,
            float(np.max(np.abs(mass_values))),
            float(np.max(symmetry_values)),
            float(np.max(np.abs(minimum_values))),
            float(np.max(norm_values)),
        )
    )
    upper = float(np.max(norm_values) + spread + arithmetic)
    maximum_symmetry = float(np.max(symmetry_values))
    minimum_response = float(np.min(minimum_values))
    contractive = bool(upper < 1.0)
    finite_closed = bool(
        root_residual < 1e-8
        and np.all(mass_values < 0.0)
        and maximum_symmetry < 1e-6
        and minimum_response > -1e-6
        and spread < 1e-4
        and contractive
    )
    return Chapter5WLCRestrictedSusceptibilityBlock(
        source=root,
        source_maximum_degree=source_maximum,
        retained_maximum_degree=retained,
        retained_mode_count=retained_count,
        beta_stacking_energy=stacking,
        angular_excluded_scale=excluded,
        maier_saupe_strength=meanfield,
        jacobian_steps=_readonly(steps),
        root_max_abs_residual=root_residual,
        interaction_weights=_readonly(weights),
        full_jacobians=tuple(full_jacobians),
        reduced_jacobians=tuple(reduced_jacobians),
        whitened_responses=tuple(whitened_responses),
        mass_slopes=_readonly(mass_values),
        symmetry_errors=_readonly(symmetry_values),
        minimum_response_eigenvalues=_readonly(minimum_values),
        response_norms=_readonly(norm_values),
        maximum_symmetry_error=maximum_symmetry,
        minimum_response_eigenvalue=minimum_response,
        step_spread_allowance=spread,
        arithmetic_allowance=arithmetic,
        response_norm_upper_bound=upper,
        center_response_contractive=contractive,
        finite_block_closed=finite_closed,
        finite_low_block_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_restricted_block_closed"
            if finite_closed
            else "chapter5_wlc_restricted_block_not_closed"
        ),
    )
