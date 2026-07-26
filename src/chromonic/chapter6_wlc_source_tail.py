"""Projected-source tails and conditional transfer bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfinitePhaseRoot,
    evaluate_chapter5_wlc_infinite_phase_residual,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_harnack_cap import (
    chapter6_self_consistent_field_oscillation_bound,
    evaluate_chapter6_wlc_harnack_schedule,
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


@dataclass(frozen=True)
class Chapter6AxisymmetricSecondMomentMarginal:
    """Finite axisymmetric reconstruction of the length-weighted marginal."""

    source: Chapter5WLCInfinitePhaseRoot
    spectral_exponents: np.ndarray
    weighted_harmonic_densities: np.ndarray
    normalized_harmonic_coefficients: np.ndarray
    diagnostic_nodes: np.ndarray
    diagnostic_values: np.ndarray
    second_moment_reconstruction_error: float
    normalization_error: float
    sampled_minimum: float
    sampled_maximum: float
    parallel_endpoint_value: float
    polynomial_global_cap: float
    coefficients_nonnegative: bool
    algebraically_closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCSourceLiftDiagnostic:
    """Finite Newton and source-lift budget without continuum promotion."""

    source: Chapter5WLCInfinitePhaseRoot
    beta_stacking_energy: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    lift_degrees: np.ndarray
    lift_residual_vectors: tuple[np.ndarray, ...]
    low_field_residual_norms: np.ndarray
    high_field_residual_norms: np.ndarray
    mass_residuals: np.ndarray
    total_residual_norms: np.ndarray
    finite_jacobian: np.ndarray
    jacobian_singular_values: np.ndarray
    jacobian_inverse_norm: float
    jacobian_condition_number: float
    newton_correction_indicator: float
    rigorous_tail_correction_indicator: float
    marginal: Chapter6AxisymmetricSecondMomentMarginal
    source_tail: Chapter6AxisymmetricSourceTailBound
    observed_high_sector_contraction: float
    universal_harnack_density_cap: float
    universal_harnack_high_sector_contraction: float
    observed_high_sector_contractive: bool
    universal_harnack_high_sector_contractive: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    newton_lipschitz_certified: bool
    continuum_source_enclosed: bool
    finite_diagnostic_closed: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _warning_safe_matrix_vector(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """Apply a finite matrix without Accelerate's false matmul warnings."""

    values = np.asarray(matrix, dtype=float)
    direction = np.asarray(vector, dtype=float)
    if (
        values.ndim != 2
        or direction.ndim != 1
        or values.shape[1] != len(direction)
        or np.any(~np.isfinite(values))
        or np.any(~np.isfinite(direction))
    ):
        raise ValueError("matrix-vector inputs must be finite and compatible")
    result = np.asarray(np.dot(values, direction), dtype=float)
    if np.any(~np.isfinite(result)):
        raise FloatingPointError("matrix-vector result is not finite")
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
    ritz_residual = float(
        np.linalg.norm(
            _warning_safe_matrix_vector(cross_block, top_vector)
        )
    )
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


def _geometric_mass_and_second(
    exponents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ratios = np.exp(exponents)
    denominators = -np.expm1(exponents)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        masses = ratios / denominators**2
        second = ratios * (1.0 + ratios) / denominators**3
    if np.any(~np.isfinite(masses)) or np.any(~np.isfinite(second)):
        raise ValueError("annealed spectral moments must be finite")
    return masses, second


def evaluate_chapter6_axisymmetric_second_moment_marginal(
    root: Chapter5WLCInfinitePhaseRoot,
    diagnostic_grid_points: int = 20001,
) -> Chapter6AxisymmetricSecondMomentMarginal:
    """Reconstruct the finite axisymmetric second-moment marginal."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    if isinstance(diagnostic_grid_points, (bool, np.bool_)) or not isinstance(
        diagnostic_grid_points,
        (Integral, np.integer),
    ):
        raise TypeError("diagnostic_grid_points must be an integer")
    point_count = int(diagnostic_grid_points)
    if point_count < 3:
        raise ValueError("diagnostic_grid_points must be at least three")

    state = root.result.state
    population = state.spectral_population
    propagator = state.propagator
    exponents = np.asarray(
        propagator.eigenvalues - root.result.lambda_effective,
        dtype=float,
    )
    if np.any(~np.isfinite(exponents)) or float(np.max(exponents)) >= 0.0:
        raise ValueError("axisymmetric marginal spectrum must be normalizable")
    masses, _ = _geometric_mass_and_second(exponents)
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
        propagator.basis.gaunt_tensors,
        eigenvectors,
        optimize=True,
    )
    raw_modes = np.einsum(
        "i,j,ij,cij->c",
        projections,
        projections,
        divided_mass,
        transformed,
        optimize=True,
    )
    second_moment = _positive_real(
        population.second_length_moment,
        "population second_length_moment",
    )
    if not math.isfinite(float(raw_modes[0])) or raw_modes[0] <= 0.0:
        raise ValueError("raw marginal second moment must be positive")
    weighted_modes = raw_modes * (second_moment / raw_modes[0])
    normalized = weighted_modes / second_moment
    degrees = np.asarray(propagator.basis.degrees, dtype=int)
    nodes = np.linspace(0.0, 1.0, point_count)
    values = np.zeros(point_count)
    for coefficient, degree in zip(normalized, degrees):
        legendre = np.zeros(int(degree) + 1)
        legendre[int(degree)] = 1.0
        values += (
            coefficient
            * math.sqrt(2.0 * degree + 1.0)
            * np.polynomial.legendre.legval(nodes, legendre)
        )
    reconstruction_error = float(abs(weighted_modes[0] - second_moment))
    normalization_error = float(abs(normalized[0] - 1.0))
    sampled_minimum = float(np.min(values))
    sampled_maximum = float(np.max(values))
    endpoint = float(np.sum(normalized * np.sqrt(2.0 * degrees + 1.0)))
    polynomial_cap = float(
        np.sum(np.abs(normalized) * np.sqrt(2.0 * degrees + 1.0))
    )
    coefficient_allowance = float(
        512.0
        * np.finfo(float).eps
        * max(1.0, float(np.max(np.abs(normalized))))
    )
    coefficients_nonnegative = bool(
        float(np.min(normalized)) >= -coefficient_allowance
    )
    tolerance = float(5e-10 * max(1.0, second_moment))
    algebraically_closed = bool(
        reconstruction_error <= tolerance
        and normalization_error <= 5e-10
        and math.isfinite(sampled_minimum)
        and math.isfinite(sampled_maximum)
        and math.isfinite(endpoint)
        and math.isfinite(polynomial_cap)
        and polynomial_cap >= sampled_maximum - coefficient_allowance
    )
    return Chapter6AxisymmetricSecondMomentMarginal(
        source=root,
        spectral_exponents=_readonly(exponents),
        weighted_harmonic_densities=_readonly(weighted_modes),
        normalized_harmonic_coefficients=_readonly(normalized),
        diagnostic_nodes=_readonly(nodes),
        diagnostic_values=_readonly(values),
        second_moment_reconstruction_error=reconstruction_error,
        normalization_error=normalization_error,
        sampled_minimum=sampled_minimum,
        sampled_maximum=sampled_maximum,
        parallel_endpoint_value=endpoint,
        polynomial_global_cap=polynomial_cap,
        coefficients_nonnegative=coefficients_nonnegative,
        algebraically_closed=algebraically_closed,
        status=(
            "chapter6_axisymmetric_second_moment_marginal_closed"
            if algebraically_closed
            else "chapter6_axisymmetric_second_moment_marginal_not_closed"
        ),
    )


def evaluate_chapter6_wlc_source_lift_diagnostic(
    root: Chapter5WLCInfinitePhaseRoot,
    lift_degrees: object,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
    jacobian_step: float = 1e-6,
) -> Chapter6WLCSourceLiftDiagnostic:
    """Measure finite source lift and Newton scales without certifying them."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    stacking = _finite_real(beta_stacking_energy, "beta_stacking_energy")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    meanfield = _nonnegative_real(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    step = _positive_real(jacobian_step, "jacobian_step")
    if isinstance(lift_degrees, (str, bytes)):
        raise TypeError("lift_degrees must be a finite degree sequence")
    try:
        raw_lifts = tuple(lift_degrees)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("lift_degrees must be a finite degree sequence") from error
    if not raw_lifts:
        raise ValueError("lift_degrees must not be empty")
    lifts = np.array(
        [_even_degree(value, "lift degree") for value in raw_lifts],
        dtype=int,
    )
    base_degree = int(root.result.state.basis.maximum_degree)
    if np.any(lifts <= base_degree) or np.any(np.diff(lifts) <= 0):
        raise ValueError(
            "lift_degrees must be strictly increasing above the base degree"
        )

    state = root.result.state
    density = _positive_real(state.target_molecular_density, "target density")
    persistence = _positive_real(
        state.propagator.persistence_length,
        "persistence_length",
    )
    base_field = np.asarray(state.field_coefficients, dtype=float)
    base_vector = np.concatenate([base_field, [root.result.lambda_effective]])

    def evaluate(vector: np.ndarray, basis) -> np.ndarray:
        return evaluate_chapter5_wlc_infinite_phase_residual(
            basis=basis,
            molecular_density=density,
            field_coefficients=vector[:-1],
            lambda_effective=float(vector[-1]),
            beta=1.0,
            stacking_energy=stacking,
            excluded_volume_scale=excluded_scale,
            persistence_length=persistence,
            maier_saupe_strength=meanfield,
        ).residual_vector

    base_basis = state.basis
    dimension = len(base_vector)
    jacobian = np.empty((dimension, dimension))
    for column in range(dimension):
        direction = np.zeros(dimension)
        direction[column] = step
        jacobian[:, column] = (
            evaluate(base_vector + direction, base_basis)
            - evaluate(base_vector - direction, base_basis)
        ) / (2.0 * step)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    if np.any(~np.isfinite(singular_values)) or singular_values[-1] <= 0.0:
        raise ValueError("finite source Jacobian must be invertible")
    inverse_norm = float(1.0 / singular_values[-1])
    condition_number = float(singular_values[0] / singular_values[-1])

    residual_vectors: list[np.ndarray] = []
    low_norms: list[float] = []
    high_norms: list[float] = []
    mass_residuals: list[float] = []
    total_norms: list[float] = []
    base_field_count = len(base_field)
    for lift in lifts:
        basis = even_legendre_wlc_basis(
            int(lift),
            max(64, 4 * int(lift) + 8),
        )
        vector = np.zeros(len(basis.degrees))
        vector[:base_field_count] = base_field
        vector[-1] = root.result.lambda_effective
        residual = np.asarray(evaluate(vector, basis), dtype=float)
        residual_vectors.append(_readonly(residual))
        low_norms.append(float(np.linalg.norm(residual[:base_field_count])))
        high_norms.append(
            float(np.linalg.norm(residual[base_field_count:-1]))
        )
        mass_residuals.append(float(abs(residual[-1])))
        total_norms.append(float(np.linalg.norm(residual)))

    marginal = evaluate_chapter6_axisymmetric_second_moment_marginal(root)
    source_tail = chapter6_axisymmetric_source_tail_bound(
        maximum_degree=base_degree,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
    )
    next_eigenvalue = float(
        -chapter6_onsager_even_eigenvalue_closed_form(base_degree + 2)
    )
    second_moment = _positive_real(
        state.second_length_moment,
        "source second_length_moment",
    )
    observed_contraction = float(
        2.0
        * excluded_scale
        * second_moment
        * marginal.polynomial_global_cap
        * next_eigenvalue
    )
    field_bound = chapter6_self_consistent_field_oscillation_bound(
        density,
        excluded_scale,
        meanfield,
    )
    contour_times = tuple(
        float(value) for value in np.round(np.arange(1.20, 2.2001, 0.05), 10)
    )
    harnack = evaluate_chapter6_wlc_harnack_schedule(
        field_oscillation_bound=field_bound,
        persistence_length=persistence,
        contour_times=contour_times,
        terminal_degree=40,
        grid_points=65537,
    )
    universal_cap = float(harnack.best.marginal_density_cap)
    universal_contraction = float(
        2.0
        * excluded_scale
        * second_moment
        * universal_cap
        * next_eigenvalue
    )
    low_values = np.asarray(low_norms)
    high_values = np.asarray(high_norms)
    mass_values = np.asarray(mass_residuals)
    total_values = np.asarray(total_norms)
    newton_indicator = float(inverse_norm * total_values[-1])
    tail_indicator = float(inverse_norm * source_tail.field_l2_tail_bound)
    diagnostics = (
        *singular_values,
        inverse_norm,
        condition_number,
        *low_values,
        *high_values,
        *mass_values,
        *total_values,
        newton_indicator,
        tail_indicator,
        observed_contraction,
        universal_cap,
        universal_contraction,
    )
    finite_closed = bool(
        marginal.algebraically_closed
        and source_tail.closed
        and harnack.closed
        and all(math.isfinite(float(value)) and value >= 0.0 for value in diagnostics)
        and len(residual_vectors) == len(lifts)
    )
    return Chapter6WLCSourceLiftDiagnostic(
        source=root,
        beta_stacking_energy=stacking,
        angular_excluded_scale=excluded_scale,
        maier_saupe_strength=meanfield,
        lift_degrees=_readonly(lifts),
        lift_residual_vectors=tuple(residual_vectors),
        low_field_residual_norms=_readonly(low_values),
        high_field_residual_norms=_readonly(high_values),
        mass_residuals=_readonly(mass_values),
        total_residual_norms=_readonly(total_values),
        finite_jacobian=_readonly(jacobian),
        jacobian_singular_values=_readonly(singular_values),
        jacobian_inverse_norm=inverse_norm,
        jacobian_condition_number=condition_number,
        newton_correction_indicator=newton_indicator,
        rigorous_tail_correction_indicator=tail_indicator,
        marginal=marginal,
        source_tail=source_tail,
        observed_high_sector_contraction=observed_contraction,
        universal_harnack_density_cap=universal_cap,
        universal_harnack_high_sector_contraction=universal_contraction,
        observed_high_sector_contractive=bool(observed_contraction < 1.0),
        universal_harnack_high_sector_contractive=bool(
            universal_contraction < 1.0
        ),
        low_projection_certified=False,
        source_specific_p2_certified=False,
        newton_lipschitz_certified=False,
        continuum_source_enclosed=False,
        finite_diagnostic_closed=finite_closed,
        status=(
            "chapter6_wlc_source_lift_diagnostic_closed"
            if finite_closed
            else "chapter6_wlc_source_lift_diagnostic_not_closed"
        ),
    )
