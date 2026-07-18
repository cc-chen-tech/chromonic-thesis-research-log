"""Projected-source tails and conditional transfer bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


@dataclass(frozen=True)
class Chapter6AxisymmetricSourceTailBound:
    """Exact-plus-envelope tail of every stationary axisymmetric field."""

    maximum_degree: int
    next_even_degree: int
    summation_terminal_degree: int
    molecular_density: float
    angular_excluded_scale: float
    summed_degrees: np.ndarray
    onsager_eigenvalues: np.ndarray
    exact_linf_partial_sum: float
    envelope_linf_partial_sum: float
    linf_remainder_bound: float
    exact_l2_squared_partial_sum: float
    envelope_l2_squared_partial_sum: float
    l2_squared_remainder_bound: float
    first_omitted_coefficient_bound: float
    field_linf_tail_bound: float
    inverse_cube_linf_tail_bound: float
    field_l2_tail_bound: float
    inverse_cube_l2_tail_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6ProjectedGeneratorIsolation:
    """Conditional infinite-generator enclosure around a projected field."""

    maximum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    persistence_length: float
    lambda_effective: float
    field_coefficients: np.ndarray
    projected_degrees: np.ndarray
    projected_generator_eigenvalues: np.ndarray
    projected_field_linf_bound: float
    high_block_upper_bound: float
    cross_block_operator_norm: float
    projected_top_eigenvalue: float
    projected_second_eigenvalue: float
    nonprincipal_spectrum_upper_bound: float
    projected_isolation_gap: float
    ritz_residual_norm: float
    temple_eigenvalue_correction: float
    source_tail: Chapter6AxisymmetricSourceTailBound
    low_mode_error_bound: float
    total_potential_uncertainty: float
    conditional_exact_gap_lower_bound: float
    conditional_tail_exponent_upper_bound: float
    admissible_low_mode_error_for_gap: float
    admissible_low_mode_error_for_normalizability: float
    conditional_gap_positive: bool
    conditional_supplied_multiplier_normalizable: bool
    conditional_only: bool
    continuum_source_enclosed: bool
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


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an even integer at least {minimum}")
    degree = int(value)
    if degree < minimum or degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def chapter6_axisymmetric_source_tail_bound(
    maximum_degree: int,
    molecular_density: float,
    angular_excluded_scale: float,
    summation_terminal_degree: int = 2000,
) -> Chapter6AxisymmetricSourceTailBound:
    """Bound omitted stationary-field modes using positivity of the ODF."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    terminal = _even_degree(
        summation_terminal_degree,
        "summation_terminal_degree",
    )
    if terminal <= maximum:
        raise ValueError(
            "summation_terminal_degree must exceed maximum_degree"
        )
    density = _positive_real(molecular_density, "molecular_density")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    degrees = np.arange(maximum + 2, terminal + 1, 2, dtype=int)
    eigenvalues = np.asarray(
        [
            chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ],
        dtype=float,
    )
    degree_values = degrees.astype(float)
    weights = 2.0 * degree_values + 1.0
    magnitudes = -eigenvalues
    exact_linf_partial = float(np.sum(weights * magnitudes))
    envelope_linf_partial = float(np.sum(weights / degree_values**3))
    exact_l2_squared_partial = float(np.sum(weights * eigenvalues**2))
    envelope_l2_squared_partial = float(
        np.sum(weights / degree_values**6)
    )

    terminal_index = terminal // 2
    linf_remainder = float(
        1.0 / (2.0 * terminal_index)
        + 1.0 / (16.0 * terminal_index**2)
    )
    l2_squared_remainder = float(
        1.0 / (64.0 * terminal_index**4)
        + 1.0 / (320.0 * terminal_index**5)
    )
    prefactor = float(2.0 * excluded_scale * density)
    field_linf = float(prefactor * (exact_linf_partial + linf_remainder))
    envelope_linf = float(
        prefactor * (envelope_linf_partial + linf_remainder)
    )
    field_l2 = float(
        prefactor
        * math.sqrt(exact_l2_squared_partial + l2_squared_remainder)
    )
    envelope_l2 = float(
        prefactor
        * math.sqrt(envelope_l2_squared_partial + l2_squared_remainder)
    )
    next_degree = maximum + 2
    first_coefficient = float(
        prefactor
        * -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
        * math.sqrt(2.0 * next_degree + 1.0)
    )
    allowance = float(
        256.0
        * np.finfo(float).eps
        * max(
            1.0,
            exact_linf_partial,
            envelope_linf_partial,
            exact_l2_squared_partial,
            envelope_l2_squared_partial,
            field_linf,
            envelope_linf,
            field_l2,
            envelope_l2,
        )
    )
    diagnostics = (
        exact_linf_partial,
        envelope_linf_partial,
        linf_remainder,
        exact_l2_squared_partial,
        envelope_l2_squared_partial,
        l2_squared_remainder,
        first_coefficient,
        field_linf,
        envelope_linf,
        field_l2,
        envelope_l2,
    )
    closed = bool(
        len(degrees) > 0
        and np.all(eigenvalues < 0.0)
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and exact_linf_partial <= envelope_linf_partial + allowance
        and exact_l2_squared_partial
        <= envelope_l2_squared_partial + allowance
        and field_linf <= envelope_linf + allowance
        and field_l2 <= envelope_l2 + allowance
    )
    return Chapter6AxisymmetricSourceTailBound(
        maximum_degree=maximum,
        next_even_degree=next_degree,
        summation_terminal_degree=terminal,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        summed_degrees=_readonly(degrees),
        onsager_eigenvalues=_readonly(eigenvalues),
        exact_linf_partial_sum=exact_linf_partial,
        envelope_linf_partial_sum=envelope_linf_partial,
        linf_remainder_bound=linf_remainder,
        exact_l2_squared_partial_sum=exact_l2_squared_partial,
        envelope_l2_squared_partial_sum=envelope_l2_squared_partial,
        l2_squared_remainder_bound=l2_squared_remainder,
        first_omitted_coefficient_bound=first_coefficient,
        field_linf_tail_bound=field_linf,
        inverse_cube_linf_tail_bound=envelope_linf,
        field_l2_tail_bound=field_l2,
        inverse_cube_l2_tail_bound=envelope_l2,
        closed=closed,
        status=(
            "chapter6_axisymmetric_source_tail_bound_closed"
            if closed
            else "chapter6_axisymmetric_source_tail_bound_not_closed"
        ),
    )


def _axisymmetric_generator(
    maximum_degree: int,
    field_coefficients: np.ndarray,
    persistence_length: float,
) -> tuple[object, np.ndarray]:
    quadrature_points = max(64, 8 * maximum_degree + 8)
    basis = even_legendre_wlc_basis(maximum_degree, quadrature_points)
    diffusion = -basis.degrees * (basis.degrees + 1.0) / (
        2.0 * persistence_length
    )
    multiplication = np.einsum(
        "c,cab->ab",
        field_coefficients,
        basis.gaunt_tensors[1:],
        optimize=True,
    )
    generator = np.diag(diffusion) - multiplication
    generator = 0.5 * (generator + generator.T)
    return basis, generator


def evaluate_chapter6_projected_generator_isolation(
    maximum_degree: int,
    field_coefficients: np.ndarray,
    molecular_density: float,
    angular_excluded_scale: float,
    persistence_length: float,
    lambda_effective: float,
    low_mode_error_bound: float = 0.0,
    summation_terminal_degree: int = 2000,
) -> Chapter6ProjectedGeneratorIsolation:
    """Enclose the infinite transfer generator conditional on its low field."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    density = _positive_real(molecular_density, "molecular_density")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    persistence = _positive_real(persistence_length, "persistence_length")
    multiplier = _finite_real(lambda_effective, "lambda_effective")
    low_error = _nonnegative_real(
        low_mode_error_bound,
        "low_mode_error_bound",
    )
    field = np.asarray(field_coefficients, dtype=float)
    expected_fields = maximum // 2
    if field.shape != (expected_fields,) or np.any(~np.isfinite(field)):
        raise ValueError(
            "field_coefficients must contain every projected nonconstant mode"
        )

    basis, projected_generator = _axisymmetric_generator(
        maximum,
        field,
        persistence,
    )
    projected_eigenvalues, projected_eigenvectors = np.linalg.eigh(
        projected_generator
    )
    if len(projected_eigenvalues) < 2:
        raise ValueError("projected generator must contain at least two modes")
    top = float(projected_eigenvalues[-1])
    second = float(projected_eigenvalues[-2])
    top_vector = projected_eigenvectors[:, -1]

    extended_field = np.zeros(maximum, dtype=float)
    extended_field[:expected_fields] = field
    _, extended_generator = _axisymmetric_generator(
        2 * maximum,
        extended_field,
        persistence,
    )
    projected_dimension = len(basis.degrees)
    cross_block = extended_generator[projected_dimension:, :projected_dimension]
    cross_norm = float(np.linalg.norm(cross_block, ord=2))
    ritz_residual = float(np.linalg.norm(cross_block @ top_vector))
    projected_field_linf = float(
        np.sum(np.abs(field) * np.sqrt(2.0 * basis.degrees[1:] + 1.0))
    )
    next_degree = maximum + 2
    high_upper = float(
        -next_degree * (next_degree + 1.0) / (2.0 * persistence)
        + projected_field_linf
    )
    nonprincipal_upper = float(max(second, high_upper) + cross_norm)
    projected_gap = float(top - nonprincipal_upper)
    if not math.isfinite(projected_gap) or projected_gap <= 0.0:
        raise ValueError("projected generator isolation gap must be positive")
    temple_correction = float(ritz_residual**2 / projected_gap)

    source_tail = chapter6_axisymmetric_source_tail_bound(
        maximum_degree=maximum,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        summation_terminal_degree=summation_terminal_degree,
    )
    if not source_tail.closed:
        raise ValueError("axisymmetric source tail must be closed")
    total_uncertainty = float(
        source_tail.field_linf_tail_bound + low_error
    )
    conditional_gap = float(projected_gap - 2.0 * total_uncertainty)
    tail_exponent_upper = float(
        top + temple_correction + total_uncertainty - multiplier
    )
    admissible_gap_error = float(
        max(0.0, 0.5 * projected_gap - source_tail.field_linf_tail_bound)
    )
    admissible_tail_error = float(
        max(
            0.0,
            multiplier
            - top
            - temple_correction
            - source_tail.field_linf_tail_bound,
        )
    )
    diagnostics = (
        *projected_eigenvalues,
        projected_field_linf,
        high_upper,
        cross_norm,
        top,
        second,
        nonprincipal_upper,
        projected_gap,
        ritz_residual,
        temple_correction,
        total_uncertainty,
        conditional_gap,
        tail_exponent_upper,
        admissible_gap_error,
        admissible_tail_error,
    )
    closed = bool(
        source_tail.closed
        and all(math.isfinite(float(value)) for value in diagnostics)
        and cross_norm >= 0.0
        and ritz_residual >= 0.0
        and temple_correction >= 0.0
        and total_uncertainty >= source_tail.field_linf_tail_bound
        and projected_gap > 0.0
    )
    return Chapter6ProjectedGeneratorIsolation(
        maximum_degree=maximum,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        persistence_length=persistence,
        lambda_effective=multiplier,
        field_coefficients=_readonly(field),
        projected_degrees=_readonly(basis.degrees),
        projected_generator_eigenvalues=_readonly(projected_eigenvalues),
        projected_field_linf_bound=projected_field_linf,
        high_block_upper_bound=high_upper,
        cross_block_operator_norm=cross_norm,
        projected_top_eigenvalue=top,
        projected_second_eigenvalue=second,
        nonprincipal_spectrum_upper_bound=nonprincipal_upper,
        projected_isolation_gap=projected_gap,
        ritz_residual_norm=ritz_residual,
        temple_eigenvalue_correction=temple_correction,
        source_tail=source_tail,
        low_mode_error_bound=low_error,
        total_potential_uncertainty=total_uncertainty,
        conditional_exact_gap_lower_bound=conditional_gap,
        conditional_tail_exponent_upper_bound=tail_exponent_upper,
        admissible_low_mode_error_for_gap=admissible_gap_error,
        admissible_low_mode_error_for_normalizability=admissible_tail_error,
        conditional_gap_positive=bool(conditional_gap > 0.0),
        conditional_supplied_multiplier_normalizable=bool(
            tail_exponent_upper < 0.0
        ),
        conditional_only=True,
        continuum_source_enclosed=False,
        closed=closed,
        status=(
            "chapter6_projected_generator_isolation_conditional"
            if closed
            else "chapter6_projected_generator_isolation_not_closed"
        ),
    )
