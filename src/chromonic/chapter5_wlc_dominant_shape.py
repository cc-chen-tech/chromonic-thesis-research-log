"""A posteriori spectral bounds for the dominant Chapter 5 WLC shape."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, Context, ROUND_CEILING, ROUND_FLOOR
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCPropagatorState,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_modal_boundary_layer import (
    Chapter5WLCModalBoundaryLayer,
    Chapter5WLCModalSquaredL2Fraction,
    evaluate_chapter5_wlc_modal_squared_l2_fraction,
)

__all__ = [
    "Chapter5WLCHarmonicTrial",
    "Chapter5WLCDominantShapeBound",
    "Chapter5WLCSpectralAngleBound",
    "evaluate_chapter5_wlc_dominant_shape_bound",
    "evaluate_chapter5_wlc_harmonic_trial",
    "evaluate_chapter5_wlc_spectral_angle_bound",
]

_GOLDEN_RATIO_CONJUGATE = (np.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class Chapter5WLCSpectralAngleBound:
    """Exact-arithmetic angle inequalities with binary64 allowances."""

    state_count: int
    rayleigh_quotient: float
    residual_norm: float
    dominant_eigenvalue: float
    subdominant_eigenvalue: float
    top_two_even_spacing: float
    rayleigh_separation: float
    rayleigh_defect: float
    normalization_defect: float
    normalization_budget: float
    spectral_budget: float
    residual_sine_bound: float
    rayleigh_defect_sine_bound: float
    selected_sine_bound: float
    temple_ordering_defect: float
    temple_ordering_allowance: float
    actual_principal_angle_sine: float
    status: str


@dataclass(frozen=True)
class Chapter5WLCHarmonicTrial:
    """Variational harmonic amplitude and its dominant-state angle bound."""

    source_state_count: int
    predicted_localization_parameter: float
    localization_parameter: float
    localization_ratio: float
    log_localization_parameter: float
    initial_log_alpha_lower: float
    initial_log_alpha_upper: float
    final_log_alpha_lower: float
    final_log_alpha_upper: float
    final_log_bracket_width: float
    endpoint_log_margin: float
    endpoint_rayleigh_margin: float
    search_iterations: int
    variational_interior: bool
    trial_coefficients: np.ndarray
    angle: Chapter5WLCSpectralAngleBound
    status: str


@dataclass(frozen=True)
class Chapter5WLCDominantShapeBound:
    """Finite-modal dominant/heat shape bound through exact product support."""

    source_state_count: int
    source_maximum_degree: int
    analysis_maximum_degree: int
    output_mode_count: int
    analysis_quadrature_points: int
    analysis_degrees: np.ndarray
    trial: Chapter5WLCHarmonicTrial
    trial_density_coefficients: np.ndarray
    dominant_density_coefficients: np.ndarray
    heat_kernel_coefficients: np.ndarray
    t0_identity_defect: float
    t0_budget: float
    trial_p0_defect: float
    dominant_p0_defect: float
    heat_p0_defect: float
    global_map_norm: float
    tangent_map_norm: float
    operator_budget: float
    coefficient_budget: float
    tangent_odf_bound: float
    global_odf_bound: float
    measured_trial_density_difference: float
    trial_heat_mismatch: float
    trial_heat_relative_mismatch: float
    heat_truncated_norm: float
    heat_tail_fraction: Chapter5WLCModalSquaredL2Fraction
    heat_tail_relative_norm_upper_decimal: Decimal
    heat_tail_relative_norm_upper: float
    relative_shape_bound: float
    direct_represented_relative_error: float
    direct_validation_upper: float
    bound_validation_defect: float
    bound_validation_allowance: float
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _readonly_int(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=int, copy=True)
    result.setflags(write=False)
    return result


def _positive_scalar(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _search_iterations(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("search_iterations must be an integer in [16, 512]")
    result = int(value)
    if not 16 <= result <= 512:
        raise ValueError("search_iterations must be in [16, 512]")
    return result


def _project_harmonic_amplitude(
    propagator: Chapter5WLCPropagatorState,
    localization_parameter: float,
) -> np.ndarray:
    alpha = _positive_scalar(localization_parameter, "localization_parameter")
    basis = propagator.basis
    theta = np.arccos(basis.grid.nodes)
    values = np.exp(-0.5 * alpha * theta**2)
    coefficients = basis.basis_values @ (basis.grid.weights * values)
    norm = float(np.linalg.norm(coefficients))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("the projected harmonic amplitude must have positive norm")
    coefficients = coefficients / norm
    if coefficients[0] < 0.0:
        coefficients = -coefficients
    if np.any(~np.isfinite(coefficients)):
        raise ValueError("the projected harmonic amplitude must be finite")
    return coefficients


def evaluate_chapter5_wlc_spectral_angle_bound(
    generator: np.ndarray,
    trial_coefficients: np.ndarray,
) -> Chapter5WLCSpectralAngleBound:
    """Bound a unit trial's angle to the dominant state of a symmetric matrix."""

    matrix = np.asarray(generator, dtype=float)
    trial = np.asarray(trial_coefficients, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2:
        raise ValueError("generator must be a square matrix with at least two states")
    state_count = len(matrix)
    if trial.shape != (state_count,):
        raise ValueError("trial coefficients have the wrong shape")
    if np.any(~np.isfinite(matrix)) or np.any(~np.isfinite(trial)):
        raise ValueError("generator and trial coefficients must be finite")
    matrix_scale = max(1.0, float(np.linalg.norm(matrix, ord=2)))
    symmetry_tolerance = (
        128.0 * np.finfo(float).eps * max(1, state_count**2) * matrix_scale
    )
    if not np.allclose(
        matrix,
        matrix.T,
        rtol=0.0,
        atol=symmetry_tolerance,
    ):
        raise ValueError("generator must be symmetric")

    norm = float(np.linalg.norm(trial))
    normalization_defect = abs(norm - 1.0)
    normalization_budget = float(
        256.0 * np.finfo(float).eps * max(1, state_count**2)
    )
    if normalization_defect > normalization_budget:
        raise ValueError("trial coefficients must be normalized")

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    dominant = float(eigenvalues[-1])
    subdominant = float(eigenvalues[-2])
    top_gap = dominant - subdominant
    rayleigh = float(trial @ (matrix @ trial))
    residual = matrix @ trial - rayleigh * trial
    residual_norm = float(np.linalg.norm(residual))
    rayleigh_separation = rayleigh - subdominant
    rayleigh_defect = dominant - rayleigh
    spectral_scale = max(
        1.0,
        matrix_scale,
        abs(rayleigh),
        abs(dominant),
        abs(subdominant),
        residual_norm,
    )
    spectral_budget = float(
        256.0
        * np.finfo(float).eps
        * max(1, state_count**3)
        * spectral_scale
    )
    gap_lower = top_gap - 2.0 * spectral_budget
    separation_lower = rayleigh_separation - 2.0 * spectral_budget
    if not np.isfinite(top_gap) or gap_lower <= 0.0:
        raise ValueError("the dominant even-sector gap is unresolved")
    if not np.isfinite(rayleigh_separation) or separation_lower <= 0.0:
        raise ValueError("the trial Rayleigh quotient does not isolate the dominant state")
    if rayleigh_defect < -spectral_budget:
        raise ValueError("the trial Rayleigh quotient exceeds the dominant eigenvalue")

    residual_upper = residual_norm + spectral_budget
    defect_upper = max(0.0, rayleigh_defect) + 2.0 * spectral_budget
    residual_bound = float(residual_upper / separation_lower)
    defect_bound = float(np.sqrt(defect_upper / gap_lower))
    if not np.isfinite(residual_bound) or not np.isfinite(defect_bound):
        raise ValueError("the spectral angle bounds must be finite")
    if defect_bound >= 1.0:
        raise ValueError("the Rayleigh-defect angle bound is unresolved")

    temple_ordering_defect = max(0.0, defect_bound - residual_bound)
    temple_ordering_allowance = float(
        32.0 * np.sqrt(spectral_budget / max(gap_lower, np.finfo(float).tiny))
    )
    if temple_ordering_defect > temple_ordering_allowance:
        raise ValueError("the Temple angle-bound ordering is numerically inconsistent")

    dominant_vector = eigenvectors[:, -1]
    overlap = min(1.0, abs(float(np.dot(trial, dominant_vector))))
    actual_sine = float(np.sqrt(max(0.0, 1.0 - overlap**2)))
    validation_allowance = 8.0 * np.sqrt(normalization_budget + spectral_budget)
    if actual_sine > defect_bound + validation_allowance:
        raise ValueError("the measured dominant angle exceeds its spectral bound")

    return Chapter5WLCSpectralAngleBound(
        state_count=state_count,
        rayleigh_quotient=rayleigh,
        residual_norm=residual_norm,
        dominant_eigenvalue=dominant,
        subdominant_eigenvalue=subdominant,
        top_two_even_spacing=float(top_gap),
        rayleigh_separation=float(rayleigh_separation),
        rayleigh_defect=float(rayleigh_defect),
        normalization_defect=float(normalization_defect),
        normalization_budget=normalization_budget,
        spectral_budget=spectral_budget,
        residual_sine_bound=residual_bound,
        rayleigh_defect_sine_bound=defect_bound,
        selected_sine_bound=defect_bound,
        temple_ordering_defect=float(temple_ordering_defect),
        temple_ordering_allowance=temple_ordering_allowance,
        actual_principal_angle_sine=actual_sine,
        status="closed",
    )


def _maximize_harmonic_rayleigh(
    propagator: Chapter5WLCPropagatorState,
    predicted_localization_parameter: float,
    search_iterations: int,
) -> tuple[float, float, float, float, float]:
    initial_lower = float(np.log(predicted_localization_parameter / 4.0))
    initial_upper = float(np.log(4.0 * predicted_localization_parameter))
    lower = initial_lower
    upper = initial_upper

    def score(log_alpha: float) -> float:
        trial = _project_harmonic_amplitude(propagator, float(np.exp(log_alpha)))
        result = float(trial @ (propagator.generator @ trial))
        if not np.isfinite(result):
            raise ValueError("the harmonic Rayleigh quotient must be finite")
        return result

    left = upper - _GOLDEN_RATIO_CONJUGATE * (upper - lower)
    right = lower + _GOLDEN_RATIO_CONJUGATE * (upper - lower)
    left_score = score(left)
    right_score = score(right)
    for _ in range(search_iterations):
        if left_score > right_score:
            upper, right, right_score = right, left, left_score
            proposed = upper - _GOLDEN_RATIO_CONJUGATE * (upper - lower)
            if not lower < proposed < right:
                break
            left = proposed
            left_score = score(left)
        else:
            lower, left, left_score = left, right, right_score
            proposed = lower + _GOLDEN_RATIO_CONJUGATE * (upper - lower)
            if not left < proposed < upper:
                break
            right = proposed
            right_score = score(right)
    optimum = float(0.5 * (lower + upper))
    optimum_score = score(optimum)
    endpoint_score = max(score(initial_lower), score(initial_upper))
    endpoint_margin = optimum_score - endpoint_score
    return lower, upper, optimum, optimum_score, endpoint_margin


def evaluate_chapter5_wlc_harmonic_trial(
    propagator: Chapter5WLCPropagatorState,
    predicted_localization_parameter: float,
    search_iterations: int = 96,
) -> Chapter5WLCHarmonicTrial:
    """Construct the variational harmonic trial and its spectral angle bound."""

    if not isinstance(propagator, Chapter5WLCPropagatorState):
        raise TypeError("propagator must be a Chapter5WLCPropagatorState")
    predicted = _positive_scalar(
        predicted_localization_parameter,
        "predicted_localization_parameter",
    )
    iterations = _search_iterations(search_iterations)
    if np.any(~np.isfinite(propagator.generator)):
        raise ValueError("the WLC generator must be finite")

    lower, upper, log_alpha, _, endpoint_rayleigh_margin = (
        _maximize_harmonic_rayleigh(
            propagator,
            predicted,
            iterations,
        )
    )
    initial_lower = float(np.log(predicted / 4.0))
    initial_upper = float(np.log(4.0 * predicted))
    endpoint_log_margin = min(
        log_alpha - initial_lower,
        initial_upper - log_alpha,
    )
    interior_tolerance = float(
        np.sqrt(np.finfo(float).eps)
        * max(1.0, initial_upper - initial_lower)
    )
    variational_interior = bool(
        endpoint_log_margin > interior_tolerance
        and endpoint_rayleigh_margin > 0.0
    )
    if not variational_interior:
        raise ValueError("the variational harmonic optimum is not interior")

    alpha = float(np.exp(log_alpha))
    coefficients = _project_harmonic_amplitude(propagator, alpha)
    angle = evaluate_chapter5_wlc_spectral_angle_bound(
        propagator.generator,
        coefficients,
    )
    return Chapter5WLCHarmonicTrial(
        source_state_count=len(propagator.eigenvalues),
        predicted_localization_parameter=predicted,
        localization_parameter=alpha,
        localization_ratio=float(alpha / predicted),
        log_localization_parameter=log_alpha,
        initial_log_alpha_lower=initial_lower,
        initial_log_alpha_upper=initial_upper,
        final_log_alpha_lower=float(lower),
        final_log_alpha_upper=float(upper),
        final_log_bracket_width=float(upper - lower),
        endpoint_log_margin=float(endpoint_log_margin),
        endpoint_rayleigh_margin=float(endpoint_rayleigh_margin),
        search_iterations=iterations,
        variational_interior=variational_interior,
        trial_coefficients=_readonly(coefficients),
        angle=angle,
        status="closed",
    )


def _decimal_sqrt_upper(value: Decimal) -> Decimal:
    if not value.is_finite() or value < 0:
        raise ValueError("the certified heat-tail fraction must be finite")
    context = Context(prec=60, rounding=ROUND_CEILING)
    root = context.sqrt(value)
    verification_context = Context(
        prec=2 * context.prec + 10,
        rounding=ROUND_FLOOR,
    )
    if verification_context.multiply(root, root) < value:
        root = context.next_plus(root)
    if verification_context.multiply(root, root) < value:
        raise ValueError("the heat-tail square-root upper projection failed")
    return root


def evaluate_chapter5_wlc_dominant_shape_bound(
    propagator: Chapter5WLCPropagatorState,
    predicted_localization_parameter: float,
    search_iterations: int = 96,
    summation_absolute_tolerance: float = 1e-12,
    maximum_tail_terms: int = 1_000_000,
) -> Chapter5WLCDominantShapeBound:
    """Propagate the spectral angle bound to the complete finite-modal ODF."""

    if not isinstance(propagator, Chapter5WLCPropagatorState):
        raise TypeError("propagator must be a Chapter5WLCPropagatorState")
    state_count = len(propagator.basis.degrees)
    if (
        propagator.generator.shape != (state_count, state_count)
        or propagator.eigenvalues.shape != (state_count,)
        or propagator.eigenvectors.shape != (state_count, state_count)
    ):
        raise ValueError("the WLC source spectral dimensions are inconsistent")

    trial = evaluate_chapter5_wlc_harmonic_trial(
        propagator,
        predicted_localization_parameter=predicted_localization_parameter,
        search_iterations=search_iterations,
    )
    source_basis = propagator.basis
    source_degree = int(source_basis.maximum_degree)
    analysis_degree = 2 * source_degree
    analysis_quadrature_points = max(
        len(source_basis.grid.nodes),
        analysis_degree + 1,
    )
    analysis_basis = even_legendre_wlc_basis(
        analysis_degree,
        analysis_quadrature_points,
    )
    tensors = np.asarray(
        analysis_basis.gaunt_tensors[:, :state_count, :state_count],
        dtype=float,
    )
    if np.any(~np.isfinite(tensors)):
        raise ValueError("the analysis Gaunt tensors must be finite")

    trial_vector = np.asarray(trial.trial_coefficients, dtype=float)
    dominant_vector = np.asarray(propagator.eigenvectors[:, -1], dtype=float)
    trial_density = np.einsum(
        "i,kij,j->k",
        trial_vector,
        tensors,
        trial_vector,
        optimize=True,
    )
    dominant_density = np.einsum(
        "i,kij,j->k",
        dominant_vector,
        tensors,
        dominant_vector,
        optimize=True,
    )
    degrees = analysis_basis.degrees.astype(float)
    heat = np.sqrt(2.0 * degrees + 1.0) * np.exp(
        -degrees
        * (degrees + 1.0)
        / (4.0 * trial.localization_parameter)
    )
    if any(np.any(~np.isfinite(values)) for values in (trial_density, dominant_density, heat)):
        raise ValueError("the dominant-shape coefficients must be finite")

    t0 = tensors[0]
    t0_identity_defect = float(np.linalg.norm(t0 - np.eye(state_count), ord=2))
    t0_budget = float(
        256.0
        * np.finfo(float).eps
        * max(1, state_count**3)
        * max(1.0, float(np.linalg.norm(t0, ord=2)))
    )
    if t0_identity_defect > t0_budget:
        raise ValueError("the analysis T0 identity exceeds its numerical budget")

    output_count = len(analysis_basis.degrees)
    global_matrix = tensors.reshape(output_count, state_count * state_count)
    tangent_matrix = np.einsum(
        "i,kij->kj",
        trial_vector,
        tensors,
        optimize=True,
    )
    projector = np.eye(state_count) - np.outer(trial_vector, trial_vector)
    global_norm = float(np.linalg.svd(global_matrix, compute_uv=False)[0])
    tangent_norm = float(
        np.linalg.svd(tangent_matrix @ projector, compute_uv=False)[0]
    )
    if not np.isfinite(global_norm) or not np.isfinite(tangent_norm):
        raise ValueError("the ODF map norms must be finite")
    operator_budget = float(
        256.0
        * np.finfo(float).eps
        * max(1, output_count * state_count**2)
        * max(1.0, global_norm, tangent_norm)
    )

    trial_norm = float(np.linalg.norm(trial_density))
    dominant_norm = float(np.linalg.norm(dominant_density))
    heat_norm = float(np.linalg.norm(heat))
    coefficient_budget = float(
        256.0
        * np.finfo(float).eps
        * max(1, output_count * state_count**2)
        * max(
            1.0,
            trial_norm,
            dominant_norm,
            heat_norm,
            global_norm,
            tangent_norm,
        )
    )
    p0_defects = (
        abs(float(trial_density[0]) - 1.0),
        abs(float(dominant_density[0]) - 1.0),
        abs(float(heat[0]) - 1.0),
    )
    if any(defect > coefficient_budget for defect in p0_defects):
        raise ValueError("a dominant-shape P0 coefficient exceeds its budget")

    sine_bound = trial.angle.selected_sine_bound
    global_upper = global_norm + operator_budget
    tangent_upper = tangent_norm + operator_budget
    trial_norm_upper = trial_norm + coefficient_budget
    tangent_odf_bound = float(
        2.0 * tangent_upper * sine_bound
        + (trial_norm_upper + global_upper) * sine_bound**2
        + coefficient_budget
    )
    global_odf_bound = float(
        np.sqrt(2.0) * global_upper * sine_bound + coefficient_budget
    )
    measured_trial_difference = float(
        np.linalg.norm(dominant_density - trial_density)
    )
    validation_allowance_absolute = 8.0 * coefficient_budget
    if measured_trial_difference > tangent_odf_bound + validation_allowance_absolute:
        raise ValueError("the measured trial-density error exceeds the tangent bound")
    if measured_trial_difference > global_odf_bound + validation_allowance_absolute:
        raise ValueError("the measured trial-density error exceeds the global bound")

    trial_heat_mismatch = float(np.linalg.norm(trial_density - heat))
    heat_norm_lower = heat_norm - coefficient_budget
    if not np.isfinite(heat_norm_lower) or heat_norm_lower <= 0.0:
        raise ValueError("the represented heat-kernel norm is unresolved")
    boundary_layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=propagator.persistence_length,
        localization_parameter=trial.localization_parameter,
    )
    heat_tail = evaluate_chapter5_wlc_modal_squared_l2_fraction(
        boundary_layer,
        maximum_degree=analysis_degree,
        summation_absolute_tolerance=summation_absolute_tolerance,
        maximum_terms=maximum_tail_terms,
    )
    if not heat_tail.converged:
        raise ValueError("the heat-kernel tail certificate did not converge")
    tail_decimal = _decimal_sqrt_upper(
        heat_tail.certified_upper_relative_omitted_squared_l2_fraction
    )
    tail_relative_upper = float(
        np.nextafter(float(tail_decimal), np.inf)
    )
    if not np.isfinite(tail_relative_upper) or not 0.0 <= tail_relative_upper <= 1.0:
        raise ValueError("the heat-kernel relative tail bound is invalid")

    mismatch_upper = trial_heat_mismatch + coefficient_budget
    relative_shape_bound = float(
        (tangent_odf_bound + mismatch_upper) / heat_norm_lower
        + tail_relative_upper
    )
    direct_represented = float(
        np.linalg.norm(dominant_density - heat) / heat_norm
    )
    direct_validation_upper = float(
        np.sqrt(direct_represented**2 + tail_relative_upper**2)
    )
    bound_validation_defect = max(
        0.0,
        direct_validation_upper - relative_shape_bound,
    )
    bound_validation_allowance = float(
        8.0 * coefficient_budget / heat_norm_lower
        + 8.0 * np.finfo(float).eps
    )
    if bound_validation_defect > bound_validation_allowance:
        raise ValueError("the direct shape validation exceeds its reported bound")

    return Chapter5WLCDominantShapeBound(
        source_state_count=state_count,
        source_maximum_degree=source_degree,
        analysis_maximum_degree=analysis_degree,
        output_mode_count=output_count,
        analysis_quadrature_points=analysis_quadrature_points,
        analysis_degrees=_readonly_int(analysis_basis.degrees),
        trial=trial,
        trial_density_coefficients=_readonly(trial_density),
        dominant_density_coefficients=_readonly(dominant_density),
        heat_kernel_coefficients=_readonly(heat),
        t0_identity_defect=t0_identity_defect,
        t0_budget=t0_budget,
        trial_p0_defect=float(p0_defects[0]),
        dominant_p0_defect=float(p0_defects[1]),
        heat_p0_defect=float(p0_defects[2]),
        global_map_norm=global_norm,
        tangent_map_norm=tangent_norm,
        operator_budget=operator_budget,
        coefficient_budget=coefficient_budget,
        tangent_odf_bound=tangent_odf_bound,
        global_odf_bound=global_odf_bound,
        measured_trial_density_difference=measured_trial_difference,
        trial_heat_mismatch=trial_heat_mismatch,
        trial_heat_relative_mismatch=float(trial_heat_mismatch / heat_norm),
        heat_truncated_norm=heat_norm,
        heat_tail_fraction=heat_tail,
        heat_tail_relative_norm_upper_decimal=tail_decimal,
        heat_tail_relative_norm_upper=tail_relative_upper,
        relative_shape_bound=relative_shape_bound,
        direct_represented_relative_error=direct_represented,
        direct_validation_upper=direct_validation_upper,
        bound_validation_defect=float(bound_validation_defect),
        bound_validation_allowance=bound_validation_allowance,
        status="closed",
    )
