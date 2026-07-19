"""Retained fixed-mass response tensors for the Chapter 5 source."""

from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math

import numpy as np

from chromonic.chapter5_wlc_infinite import Chapter5WLCInfinitePhaseRoot
from chromonic.chapter5_wlc_restricted_low_block import (
    evaluate_chapter5_wlc_restricted_susceptibility_block,
)
from chromonic.chapter6_wlc_low_tensor import (
    _decreasing_steps,
    _finite_real,
    _nonnegative_real,
    _positive_integer,
    _positive_real,
    _readonly,
    _solve_fixed_mass_lambda,
)


@dataclass(frozen=True)
class Chapter5WLCRestrictedFixedMassResponseTensor:
    """Finite tensor diagnostic on a retained low Legendre block."""

    source: Chapter5WLCInfinitePhaseRoot
    source_maximum_degree: int
    retained_maximum_degree: int
    retained_mode_count: int
    beta_stacking_energy: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    direction_count: int
    direction_degrees: np.ndarray
    interaction_weights: np.ndarray
    tensor_steps: np.ndarray
    response_jacobian_steps: np.ndarray
    mass_tolerance: float
    fixed_mass_lambda_shifts: np.ndarray
    fixed_mass_residuals: np.ndarray
    tensor_estimates: np.ndarray
    slice_operator_norms: np.ndarray
    tensor_frobenius_norms: np.ndarray
    slice_cauchy_bounds: np.ndarray
    tensor_permutation_defects: np.ndarray
    maximum_mass_residual: float
    maximum_tensor_permutation_defect: float
    step_spread_allowance: float
    arithmetic_allowance: float
    finite_tensor_norm_upper_diagnostic: float
    finite_tensor_diagnostic_closed: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _fixed_mass_restricted_response(
    root: Chapter5WLCInfinitePhaseRoot,
    field: np.ndarray,
    *,
    retained_maximum_degree: int,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
    response_jacobian_steps: np.ndarray,
    mass_tolerance: float,
) -> tuple[np.ndarray, float, float]:
    residual = _solve_fixed_mass_lambda(
        root,
        field,
        beta_stacking_energy,
        angular_excluded_scale,
        maier_saupe_strength,
        mass_tolerance,
    )
    shifted_root = replace(
        root,
        result=residual,
        converged=True,
        status="wlc_infinite_phase_restricted_fixed_mass_probe",
    )
    block = evaluate_chapter5_wlc_restricted_susceptibility_block(
        shifted_root,
        retained_maximum_degree=retained_maximum_degree,
        beta_stacking_energy=beta_stacking_energy,
        angular_excluded_scale=angular_excluded_scale,
        maier_saupe_strength=maier_saupe_strength,
        jacobian_steps=response_jacobian_steps,
    )
    response = np.asarray(block.whitened_responses[-1], dtype=float)
    return (
        0.5 * (response + response.T),
        float(residual.lambda_effective - root.result.lambda_effective),
        float(abs(residual.relative_mass_residual)),
    )


def evaluate_chapter5_wlc_restricted_fixed_mass_response_tensor(
    root: Chapter5WLCInfinitePhaseRoot,
    *,
    retained_maximum_degree: int,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
    direction_count: int | None = None,
    tensor_steps: object = (3e-4, 1e-4, 3e-5),
    response_jacobian_steps: object = (3e-6, 1e-6),
    mass_tolerance: float = 1e-12,
) -> Chapter5WLCRestrictedFixedMassResponseTensor:
    """Differentiate a retained response while holding higher fields fixed."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    state = root.result.state
    source_maximum = int(state.basis.maximum_degree)
    if isinstance(retained_maximum_degree, (bool, np.bool_)) or not isinstance(
        retained_maximum_degree,
        (int, np.integer),
    ):
        raise TypeError("retained_maximum_degree must be an even integer")
    retained = int(retained_maximum_degree)
    if retained < 2 or retained % 2 or retained > source_maximum:
        raise ValueError(
            "retained_maximum_degree must be even and inside the source basis"
        )
    retained_count = retained // 2
    count = retained_count if direction_count is None else _positive_integer(
        direction_count,
        "direction_count",
    )
    if count > retained_count:
        raise ValueError("direction_count cannot exceed retained mode count")
    stacking = _finite_real(
        beta_stacking_energy,
        "beta_stacking_energy",
    )
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    meanfield = _nonnegative_real(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    tensor_step_values = _decreasing_steps(tensor_steps, "tensor_steps")
    response_steps = _decreasing_steps(
        response_jacobian_steps,
        "response_jacobian_steps",
    )
    tolerance = _positive_real(mass_tolerance, "mass_tolerance")
    density = _positive_real(
        state.target_molecular_density,
        "target molecular density",
    )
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
    center_field = np.asarray(state.field_coefficients, dtype=float)
    source_mode_count = len(center_field)

    tensor_values = np.empty(
        (len(tensor_step_values), retained_count, retained_count, count),
        dtype=float,
    )
    lambda_shifts = np.empty(
        (len(tensor_step_values), count, 2),
        dtype=float,
    )
    mass_residuals = np.empty_like(lambda_shifts)
    for step_index, step in enumerate(tensor_step_values):
        for direction in range(count):
            perturbation = np.zeros(source_mode_count, dtype=float)
            perturbation[direction] = step * square_roots[direction]
            plus, plus_lambda, plus_mass = _fixed_mass_restricted_response(
                root,
                center_field + perturbation,
                retained_maximum_degree=retained,
                beta_stacking_energy=stacking,
                angular_excluded_scale=excluded,
                maier_saupe_strength=meanfield,
                response_jacobian_steps=response_steps,
                mass_tolerance=tolerance,
            )
            minus, minus_lambda, minus_mass = _fixed_mass_restricted_response(
                root,
                center_field - perturbation,
                retained_maximum_degree=retained,
                beta_stacking_energy=stacking,
                angular_excluded_scale=excluded,
                maier_saupe_strength=meanfield,
                response_jacobian_steps=response_steps,
                mass_tolerance=tolerance,
            )
            tensor_values[step_index, :, :, direction] = (
                plus - minus
            ) / (2.0 * step)
            lambda_shifts[step_index, direction] = (plus_lambda, minus_lambda)
            mass_residuals[step_index, direction] = (plus_mass, minus_mass)

    slice_norms = np.empty((len(tensor_step_values), count), dtype=float)
    frobenius = np.empty(len(tensor_step_values), dtype=float)
    cauchy = np.empty(len(tensor_step_values), dtype=float)
    permutation_defects = np.empty(len(tensor_step_values), dtype=float)
    permutations = tuple(itertools.permutations((0, 1, 2)))
    for step_index, tensor in enumerate(tensor_values):
        for direction in range(count):
            symmetric_slice = 0.5 * (
                tensor[:, :, direction] + tensor[:, :, direction].T
            )
            slice_norms[step_index, direction] = np.linalg.norm(
                symmetric_slice,
                ord=2,
            )
        frobenius[step_index] = np.linalg.norm(tensor)
        cauchy[step_index] = np.linalg.norm(slice_norms[step_index])
        cube = tensor[:count, :count, :count]
        permutation_defects[step_index] = max(
            float(np.max(np.abs(cube - np.transpose(cube, axes))))
            for axes in permutations
        )

    maximum_mass = float(np.max(mass_residuals))
    maximum_permutation = float(np.max(permutation_defects))
    spread = float(np.max(cauchy) - np.min(cauchy))
    arithmetic = float(
        8192.0
        * np.finfo(float).eps
        * max(
            1.0,
            float(np.max(np.abs(tensor_values))),
            float(np.max(slice_norms)),
            float(np.max(frobenius)),
            float(np.max(cauchy)),
            float(np.max(np.abs(lambda_shifts))),
        )
    )
    upper = float(np.max(cauchy) + spread + arithmetic)
    closed = bool(
        maximum_mass <= 4.0 * tolerance
        and np.all(np.isfinite(tensor_values))
        and np.all(slice_norms > 0.0)
        and maximum_permutation < 1e-3
        and spread < 1e-2
        and upper > 0.0
    )
    return Chapter5WLCRestrictedFixedMassResponseTensor(
        source=root,
        source_maximum_degree=source_maximum,
        retained_maximum_degree=retained,
        retained_mode_count=retained_count,
        beta_stacking_energy=stacking,
        angular_excluded_scale=excluded,
        maier_saupe_strength=meanfield,
        direction_count=count,
        direction_degrees=_readonly(state.basis.degrees[1 : count + 1]),
        interaction_weights=_readonly(weights),
        tensor_steps=_readonly(tensor_step_values),
        response_jacobian_steps=_readonly(response_steps),
        mass_tolerance=tolerance,
        fixed_mass_lambda_shifts=_readonly(lambda_shifts),
        fixed_mass_residuals=_readonly(mass_residuals),
        tensor_estimates=_readonly(tensor_values),
        slice_operator_norms=_readonly(slice_norms),
        tensor_frobenius_norms=_readonly(frobenius),
        slice_cauchy_bounds=_readonly(cauchy),
        tensor_permutation_defects=_readonly(permutation_defects),
        maximum_mass_residual=maximum_mass,
        maximum_tensor_permutation_defect=maximum_permutation,
        step_spread_allowance=spread,
        arithmetic_allowance=arithmetic,
        finite_tensor_norm_upper_diagnostic=upper,
        finite_tensor_diagnostic_closed=closed,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_restricted_tensor_closed"
            if closed
            else "chapter5_wlc_restricted_tensor_not_closed"
        ),
    )
