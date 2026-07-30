"""Finite fixed-mass response tensors for the Chapter 6 WLC source."""

from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfinitePhaseResidual,
    Chapter5WLCInfinitePhaseRoot,
    evaluate_chapter5_wlc_infinite_phase_residual,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


@dataclass(frozen=True)
class Chapter6WLCFixedMassResponseTensor:
    """Finite derivative tensor of the whitened fixed-mass response."""

    source: Chapter5WLCInfinitePhaseRoot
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
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.finite_tensor_diagnostic_closed
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_fixed_mass_tensor_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCLowTensorRemainderTarget:
    """Outward remainder allowance after the finite linear tensor term."""

    tensor: Chapter6WLCFixedMassResponseTensor
    working_field_radius: float
    total_interaction_embedding: float
    low_response_variation_budget: float
    working_energy_radius: float
    linear_variation_diagnostic: float
    outward_remainder_allowance: float
    outward_tensor_variation_allowance: float
    remainder_target_positive: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.tensor.closed
            and self.remainder_target_positive
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_low_tensor_target_open"
        )


@dataclass(frozen=True)
class Chapter6WLCMixedFourthResponseTarget:
    """Sufficient mixed-sector fourth-response target from Taylor's formula."""

    working_energy_radius: float
    outward_tensor_variation_allowance: float
    pure_low_fourth_tensor_upper: float
    taylor_integral_factor: float
    quadratic_tensor_ceiling: float
    triangle_mixed_tensor_target: float
    mixed_fourth_tensor_target: float
    maximum_quadratic_tensor_eigenvalue: float
    exact_taylor_remainder_closed: bool
    orthogonal_sector_reduction_closed: bool
    mixed_target_positive: bool
    mixed_fourth_response_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_taylor_remainder_closed
            and self.orthogonal_sector_reduction_closed
            and self.mixed_target_positive
            and not self.mixed_fourth_response_certified
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_mixed_fourth_response_target_open"
        )


def _readonly(values: np.ndarray) -> np.ndarray:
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


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def evaluate_chapter6_wlc_mixed_fourth_response_target(
    working_energy_radius: float,
    outward_tensor_variation_allowance: float,
    pure_low_fourth_tensor_upper: float,
) -> Chapter6WLCMixedFourthResponseTarget:
    """Reduce the low/high fourth-response closure to one scalar target.

    For the low projected Hessian ``B=D^2 F`` and an energy displacement
    ``x=u+v`` in orthogonal low/high sectors, Taylor's integral remainder is

    ``int_0^1 (1-t) D^4 F(tx)[x,x] dt``.

    If the pure-low fourth block is bounded by ``a`` and every block carrying
    at least one high argument is bounded by ``b``, its quadratic majorant is
    the largest eigenvalue of ``[[a,b],[b,b]]``.  The returned value is the
    largest downward-rounded ``b`` that fits the supplied variation budget.
    """

    radius = _positive_real(
        working_energy_radius,
        "working_energy_radius",
    )
    allowance = _positive_real(
        outward_tensor_variation_allowance,
        "outward_tensor_variation_allowance",
    )
    pure_low = _nonnegative_real(
        pure_low_fourth_tensor_upper,
        "pure_low_fourth_tensor_upper",
    )
    taylor_factor = 0.5
    ceiling = float(allowance / (taylor_factor * radius))
    if pure_low >= ceiling:
        raise ValueError(
            "pure_low_fourth_tensor_upper exhausts the Taylor remainder budget"
        )

    residual = float(ceiling - pure_low)
    discriminant = float(
        residual * residual + 4.0 * ceiling * residual
    )
    mixed_target = float(
        0.5 * (-residual + math.sqrt(discriminant))
    )
    mixed_target = math.nextafter(mixed_target, -math.inf)

    def quadratic_eigenvalue(mixed: float) -> float:
        return float(
            0.5
            * (
                pure_low
                + mixed
                + math.sqrt(
                    (pure_low - mixed) ** 2 + 4.0 * mixed**2
                )
            )
        )

    maximum_eigenvalue = quadratic_eigenvalue(mixed_target)
    while maximum_eigenvalue > ceiling:
        mixed_target = math.nextafter(mixed_target, -math.inf)
        maximum_eigenvalue = quadratic_eigenvalue(mixed_target)

    triangle_target = float(max(0.0, allowance / radius - pure_low))
    exact_taylor = bool(
        taylor_factor == 0.5
        and maximum_eigenvalue <= ceiling
        and taylor_factor * radius * maximum_eigenvalue <= allowance
        * (1.0 + 8.0 * np.finfo(float).eps)
    )
    orthogonal_reduction = bool(
        pure_low >= 0.0
        and mixed_target > 0.0
        and maximum_eigenvalue >= max(pure_low, mixed_target)
    )
    positive = bool(mixed_target > 0.0)
    return Chapter6WLCMixedFourthResponseTarget(
        working_energy_radius=radius,
        outward_tensor_variation_allowance=allowance,
        pure_low_fourth_tensor_upper=pure_low,
        taylor_integral_factor=taylor_factor,
        quadratic_tensor_ceiling=ceiling,
        triangle_mixed_tensor_target=triangle_target,
        mixed_fourth_tensor_target=mixed_target,
        maximum_quadratic_tensor_eigenvalue=maximum_eigenvalue,
        exact_taylor_remainder_closed=exact_taylor,
        orthogonal_sector_reduction_closed=orthogonal_reduction,
        mixed_target_positive=positive,
        mixed_fourth_response_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_mixed_fourth_response_target_open"
            if exact_taylor and orthogonal_reduction and positive
            else "chapter6_wlc_mixed_fourth_response_target_not_open"
        ),
    )


def _decreasing_steps(values: object, name: str) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a finite real sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a finite real sequence") from error
    if len(raw) < 2:
        raise ValueError(f"{name} must contain at least two values")
    steps = np.asarray(
        [_positive_real(value, f"{name} entry") for value in raw],
        dtype=float,
    )
    if np.any(np.diff(steps) >= 0.0):
        raise ValueError(f"{name} must be strictly decreasing")
    return steps


def _phase_residual(
    root: Chapter5WLCInfinitePhaseRoot,
    field: np.ndarray,
    lambda_effective: float,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
) -> Chapter5WLCInfinitePhaseResidual:
    state = root.result.state
    return evaluate_chapter5_wlc_infinite_phase_residual(
        basis=state.basis,
        molecular_density=state.target_molecular_density,
        field_coefficients=field,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=beta_stacking_energy,
        excluded_volume_scale=angular_excluded_scale,
        persistence_length=state.propagator.persistence_length,
        maier_saupe_strength=maier_saupe_strength,
    )


def _solve_fixed_mass_lambda(
    root: Chapter5WLCInfinitePhaseRoot,
    field: np.ndarray,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
    mass_tolerance: float,
) -> Chapter5WLCInfinitePhaseResidual:
    center_field = np.asarray(root.result.state.field_coefficients, dtype=float)
    basis = root.result.state.basis
    field_shift = np.asarray(field, dtype=float) - center_field
    field_linf_shift = float(
        np.sum(
            np.abs(field_shift)
            * np.sqrt(2.0 * basis.degrees[1:].astype(float) + 1.0)
        )
    )
    center_lambda = float(root.result.lambda_effective)
    bracket_radius = max(1e-8, field_linf_shift + 1e-8)

    def evaluate(lambda_effective: float) -> Chapter5WLCInfinitePhaseResidual:
        return _phase_residual(
            root,
            field,
            lambda_effective,
            beta_stacking_energy,
            angular_excluded_scale,
            maier_saupe_strength,
        )

    lower = center_lambda - bracket_radius
    upper = center_lambda + bracket_radius
    lower_result = evaluate(lower)
    upper_result = evaluate(upper)
    for _ in range(24):
        if (
            lower_result.relative_mass_residual >= 0.0
            and upper_result.relative_mass_residual <= 0.0
        ):
            break
        bracket_radius *= 2.0
        lower = center_lambda - bracket_radius
        upper = center_lambda + bracket_radius
        lower_result = evaluate(lower)
        upper_result = evaluate(upper)
    else:
        raise RuntimeError("fixed-mass lambda bracket did not close")

    best = min(
        (lower_result, upper_result),
        key=lambda result: abs(result.relative_mass_residual),
    )
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        middle_result = evaluate(midpoint)
        if abs(middle_result.relative_mass_residual) < abs(
            best.relative_mass_residual
        ):
            best = middle_result
        if abs(middle_result.relative_mass_residual) <= mass_tolerance:
            return middle_result
        if middle_result.relative_mass_residual > 0.0:
            lower = midpoint
        else:
            upper = midpoint
    if abs(best.relative_mass_residual) > 4.0 * mass_tolerance:
        raise RuntimeError("fixed-mass lambda bisection did not converge")
    return best


def _fixed_mass_whitened_response(
    root: Chapter5WLCInfinitePhaseRoot,
    field: np.ndarray,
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
        status="wlc_infinite_phase_fixed_mass_probe",
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        shifted_root,
        beta_stacking_energy=beta_stacking_energy,
        angular_excluded_scale=angular_excluded_scale,
        maier_saupe_strength=maier_saupe_strength,
        jacobian_steps=response_jacobian_steps,
    )
    response = np.asarray(block.whitened_responses[-1], dtype=float)
    symmetric = 0.5 * (response + response.T)
    return (
        symmetric,
        float(residual.lambda_effective - root.result.lambda_effective),
        float(abs(residual.relative_mass_residual)),
    )


def evaluate_chapter6_wlc_fixed_mass_response_tensor(
    root: Chapter5WLCInfinitePhaseRoot,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
    direction_count: int | None = None,
    tensor_steps: object = (3e-4, 1e-4, 3e-5),
    response_jacobian_steps: object = (3e-6, 1e-6),
    mass_tolerance: float = 1e-12,
) -> Chapter6WLCFixedMassResponseTensor:
    """Differentiate the finite whitened response along fixed-mass paths."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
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

    state = root.result.state
    mode_count = len(state.field_coefficients)
    count = mode_count if direction_count is None else _positive_integer(
        direction_count,
        "direction_count",
    )
    if count > mode_count:
        raise ValueError("direction_count cannot exceed the source mode count")
    density = float(state.target_molecular_density)
    weights = np.asarray(
        -2.0 * excluded * density * state.basis.onsager_eigenvalues[1:],
        dtype=float,
    )
    weights[0] += meanfield * density / 5.0
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("interaction weights must be finite and positive")
    square_roots = np.sqrt(weights)
    center_field = np.asarray(state.field_coefficients, dtype=float)

    tensor_values = np.empty(
        (len(tensor_step_values), mode_count, mode_count, count),
        dtype=float,
    )
    lambda_shifts = np.empty(
        (len(tensor_step_values), count, 2),
        dtype=float,
    )
    mass_residuals = np.empty_like(lambda_shifts)
    for step_index, step in enumerate(tensor_step_values):
        for direction in range(count):
            perturbation = np.zeros(mode_count, dtype=float)
            perturbation[direction] = step * square_roots[direction]
            plus, plus_lambda, plus_mass = _fixed_mass_whitened_response(
                root,
                center_field + perturbation,
                stacking,
                excluded,
                meanfield,
                response_steps,
                tolerance,
            )
            minus, minus_lambda, minus_mass = _fixed_mass_whitened_response(
                root,
                center_field - perturbation,
                stacking,
                excluded,
                meanfield,
                response_steps,
                tolerance,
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
    upper_diagnostic = float(np.max(cauchy) + spread + arithmetic)
    closed = bool(
        maximum_mass <= 4.0 * tolerance
        and np.all(np.isfinite(tensor_values))
        and np.all(slice_norms > 0.0)
        and maximum_permutation < 1e-3
        and spread < 1e-2
        and upper_diagnostic > 0.0
    )
    return Chapter6WLCFixedMassResponseTensor(
        source=root,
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
        finite_tensor_norm_upper_diagnostic=upper_diagnostic,
        finite_tensor_diagnostic_closed=closed,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_fixed_mass_tensor_closed"
            if closed
            else "chapter6_wlc_fixed_mass_tensor_not_closed"
        ),
    )


def evaluate_chapter6_wlc_low_tensor_remainder_target(
    tensor: Chapter6WLCFixedMassResponseTensor,
    working_field_radius: float,
    total_interaction_embedding: float,
    low_response_variation_budget: float,
) -> Chapter6WLCLowTensorRemainderTarget:
    """Subtract the finite linear tensor term from one variation budget."""

    if not isinstance(tensor, Chapter6WLCFixedMassResponseTensor):
        raise TypeError("tensor must be a Chapter6WLCFixedMassResponseTensor")
    if not tensor.closed:
        raise ValueError("finite tensor diagnostic must be closed")
    field_radius = _positive_real(
        working_field_radius,
        "working_field_radius",
    )
    embedding = _positive_real(
        total_interaction_embedding,
        "total_interaction_embedding",
    )
    variation_budget = _finite_real(
        low_response_variation_budget,
        "low_response_variation_budget",
    )
    energy_radius = float(field_radius / embedding)
    linear = float(
        tensor.finite_tensor_norm_upper_diagnostic * energy_radius
    )
    remainder = float(variation_budget - linear)
    tensor_variation = float(remainder / energy_radius)
    positive = bool(remainder > 0.0)
    return Chapter6WLCLowTensorRemainderTarget(
        tensor=tensor,
        working_field_radius=field_radius,
        total_interaction_embedding=embedding,
        low_response_variation_budget=variation_budget,
        working_energy_radius=energy_radius,
        linear_variation_diagnostic=linear,
        outward_remainder_allowance=remainder,
        outward_tensor_variation_allowance=tensor_variation,
        remainder_target_positive=positive,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_low_tensor_target_open"
            if positive
            else "chapter6_wlc_low_tensor_target_closed"
        ),
    )
