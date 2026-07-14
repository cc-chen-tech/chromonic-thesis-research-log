"""Exact dominant/excited decomposition of the annealed WLC population."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCPropagatorState
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCSpectralPopulation,
    spectral_geometric_divided_difference,
    spectral_geometric_moments,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
)


@dataclass(frozen=True)
class Chapter5WLCPopulationRemainder:
    """Exact finite-modal population blocks and low-level diagnostics."""

    source_state_count: int
    source_mode_count: int
    dominant_index: int
    dominant_projection: float
    tail_gap: float
    top_two_even_spacing: float
    dominant_gap_tolerance: float
    minimum_excited_spacing: float | None
    minimum_excited_spacing_tolerance: float | None
    minimum_excited_scaled_gap_ratio: float | None
    near_degenerate_excited_subspace: bool
    dominant_coefficients: np.ndarray
    dominant_excited_cross: np.ndarray
    excited_diagonal: np.ndarray
    excited_excited_cross: np.ndarray
    remainder_coefficients: np.ndarray
    reconstructed_coefficients: np.ndarray
    population_coefficients: np.ndarray
    reconstruction_defects: np.ndarray
    max_abs_reconstruction_defect: float
    reconstruction_defect_norm: float
    remainder_norm: float
    triangle_bound: float
    t0_identity_defect: float
    t0_budget: float
    p0_coefficient_defect: float
    reconstructed_p0_defect: float
    coefficient_budget: float
    triangle_allowance: float
    status: str


@dataclass(frozen=True)
class Chapter5WLCPopulationKernelConditionalLaw:
    """Scalar kernel law conditional on the two supplied rigid asymptotes."""

    tail_gap_amplitude: float
    curvature_amplitude: float
    localization_amplitude: float
    omega_amplitude: float
    top_two_even_spacing_amplitude: float
    r01_power: float
    r11_power: float
    r01_amplitude: float
    r11_amplitude: float
    claim_label: str


@dataclass(frozen=True)
class Chapter5WLCPopulationKernelEffectivePowers:
    """Numerical evidence from actual tail-gap and even-spacing endpoints."""

    left_persistence_length: float
    right_persistence_length: float
    left_tail_gap: float
    right_tail_gap: float
    left_top_two_even_spacing: float
    right_top_two_even_spacing: float
    left_r01: float
    right_r01: float
    left_r11: float
    right_r11: float
    tail_gap_power: float
    top_two_even_spacing_power: float
    r01_power: float
    r11_power: float
    evidence_label: str


def _gap_tolerance(left: float, right: float) -> float:
    return float(
        64.0 * np.finfo(float).eps * max(1.0, abs(float(left)), abs(float(right)))
    )


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _require_finite_derived(name: str, values: object) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"derived {name} must be finite")


def _require_positive_finite_derived(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"derived {name} must be finite and positive")
    return result


def _positive_finite_scalar(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _stable_log_ratio(right: float, left: float, name: str) -> float:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        relative_change = (right - left) / left
    if np.isfinite(relative_change) and relative_change > -1.0:
        result = float(np.log1p(relative_change))
    else:
        result = float(np.log(right) - np.log(left))
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def chapter5_wlc_population_kernel_r01(
    tail_gap: float,
    top_two_even_spacing: float,
) -> float:
    """Return the stable m=1 dominant-excited population-kernel ratio."""

    tau = _positive_finite_scalar(tail_gap, "tail_gap")
    spacing = _positive_finite_scalar(
        top_two_even_spacing,
        "top_two_even_spacing",
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        tail_factor = -np.expm1(-tau)
        spacing_factor = -np.expm1(-spacing)
        combined_factor = -np.expm1(-(tau + spacing))
        ratio = (tail_factor / combined_factor) * (spacing_factor / spacing)
    return float(ratio)


def chapter5_wlc_population_kernel_r11(
    tail_gap: float,
    top_two_even_spacing: float,
) -> float:
    """Return the stable m=1 first-excited diagonal population-kernel ratio."""

    tau = _positive_finite_scalar(tail_gap, "tail_gap")
    spacing = _positive_finite_scalar(
        top_two_even_spacing,
        "top_two_even_spacing",
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        tail_factor = -np.expm1(-tau)
        combined_factor = -np.expm1(-(tau + spacing))
        ratio = np.exp(-spacing) * (tail_factor / combined_factor) ** 2
    return float(ratio)


def _stable_log_one_minus_exp_change(
    value: float,
    delta: float,
    name: str,
) -> float:
    if delta == 0.0:
        return 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        relative_change = (
            np.exp(-value)
            * (-np.expm1(-delta))
            / (-np.expm1(-value))
        )
        result = float(np.log1p(relative_change))
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if result == 0.0:
        raise ValueError(f"{name} is numerically unresolved")
    return result


def _stable_fsum(values: tuple[float, ...], name: str) -> float:
    try:
        result = float(fsum(values))
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _population_kernel_log_changes(
    left_tau: float,
    right_tau: float,
    left_spacing: float,
    right_spacing: float,
) -> tuple[float, float]:
    delta_tau = right_tau - left_tau
    delta_spacing = right_spacing - left_spacing
    left_combined = _stable_fsum(
        (left_tau, left_spacing),
        "left combined population-kernel control",
    )
    delta_combined = _stable_fsum(
        (delta_tau, delta_spacing),
        "combined population-kernel control change",
    )
    tail_change = _stable_log_one_minus_exp_change(
        left_tau,
        delta_tau,
        "tail F change",
    )
    spacing_change = _stable_log_one_minus_exp_change(
        left_spacing,
        delta_spacing,
        "spacing F change",
    )
    combined_change = _stable_log_one_minus_exp_change(
        left_combined,
        delta_combined,
        "combined F change",
    )
    log_spacing_change = _stable_log_ratio(
        right_spacing,
        left_spacing,
        "spacing log change",
    )
    r01_change = _stable_fsum(
        (
            tail_change,
            spacing_change,
            -log_spacing_change,
            -combined_change,
        ),
        "R01 log change",
    )
    r11_change = _stable_fsum(
        (
            -delta_spacing,
            2.0 * tail_change,
            -2.0 * combined_change,
        ),
        "R11 log change",
    )
    return r01_change, r11_change


def derive_chapter5_wlc_population_kernel_conditional_law(
    asymptote: Chapter5WLCRigidBinodalAsymptote,
) -> Chapter5WLCPopulationKernelConditionalLaw:
    """Derive no-fit scalar kernel powers conditional on both rigid input laws."""

    if not isinstance(asymptote, Chapter5WLCRigidBinodalAsymptote):
        raise TypeError("asymptote must be a Chapter5WLCRigidBinodalAsymptote")
    tail_amplitude = _positive_finite_scalar(
        asymptote.tail_gap_amplitude,
        "asymptote.tail_gap_amplitude",
    )
    curvature_amplitude = _positive_finite_scalar(
        asymptote.curvature_amplitude,
        "asymptote.curvature_amplitude",
    )
    localization_amplitude = _positive_finite_scalar(
        asymptote.localization_amplitude,
        "asymptote.localization_amplitude",
    )
    omega_amplitude = _require_positive_finite_derived(
        "omega_amplitude",
        np.sqrt(curvature_amplitude),
    )
    relative_consistency_error = (
        abs(omega_amplitude - localization_amplitude)
        / max(omega_amplitude, localization_amplitude)
    )
    if relative_consistency_error > 64.0 * np.finfo(float).eps:
        raise ValueError(
            "rigid curvature and localization amplitudes are inconsistent"
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        top_two_even_spacing_amplitude = _require_positive_finite_derived(
            "top_two_even_spacing_amplitude",
            np.multiply(2.0, omega_amplitude),
        )
        r01_amplitude = _require_positive_finite_derived(
            "r01_amplitude",
            np.divide(tail_amplitude, top_two_even_spacing_amplitude),
        )
        r11_amplitude = _require_positive_finite_derived(
            "r11_amplitude",
            np.multiply(r01_amplitude, r01_amplitude),
        )
    return Chapter5WLCPopulationKernelConditionalLaw(
        tail_gap_amplitude=tail_amplitude,
        curvature_amplitude=curvature_amplitude,
        localization_amplitude=localization_amplitude,
        omega_amplitude=omega_amplitude,
        top_two_even_spacing_amplitude=top_two_even_spacing_amplitude,
        r01_power=-3.0 / 10.0,
        r11_power=-3.0 / 5.0,
        r01_amplitude=r01_amplitude,
        r11_amplitude=r11_amplitude,
        claim_label="conditional_scalar_kernel_law",
    )


def evaluate_chapter5_wlc_population_kernel_effective_powers(
    left_persistence_length: float,
    right_persistence_length: float,
    left_tail_gap: float,
    right_tail_gap: float,
    left_top_two_even_spacing: float,
    right_top_two_even_spacing: float,
) -> Chapter5WLCPopulationKernelEffectivePowers:
    """Return numerical-evidence slopes from actual endpoint tau and spacing."""

    left_persistence = _positive_finite_scalar(
        left_persistence_length,
        "left_persistence_length",
    )
    right_persistence = _positive_finite_scalar(
        right_persistence_length,
        "right_persistence_length",
    )
    left_tau = _positive_finite_scalar(left_tail_gap, "left_tail_gap")
    right_tau = _positive_finite_scalar(right_tail_gap, "right_tail_gap")
    left_spacing = _positive_finite_scalar(
        left_top_two_even_spacing,
        "left_top_two_even_spacing",
    )
    right_spacing = _positive_finite_scalar(
        right_top_two_even_spacing,
        "right_top_two_even_spacing",
    )
    if right_persistence <= left_persistence:
        raise ValueError("persistence endpoints must be strictly increasing")

    left_r01 = chapter5_wlc_population_kernel_r01(left_tau, left_spacing)
    right_r01 = chapter5_wlc_population_kernel_r01(right_tau, right_spacing)
    left_r11 = chapter5_wlc_population_kernel_r11(left_tau, left_spacing)
    right_r11 = chapter5_wlc_population_kernel_r11(right_tau, right_spacing)
    r01_log_change, r11_log_change = _population_kernel_log_changes(
        left_tau,
        right_tau,
        left_spacing,
        right_spacing,
    )
    persistence_log_span = _stable_log_ratio(
        right_persistence,
        left_persistence,
        "persistence log span",
    )
    if persistence_log_span <= 0.0:
        raise ValueError("persistence log span must be finite and positive")

    def endpoint_power(left_value: float, right_value: float) -> float:
        return float(
            _stable_log_ratio(
                right_value,
                left_value,
                "endpoint observable log ratio",
            )
            / persistence_log_span
        )

    powers = (
        endpoint_power(left_tau, right_tau),
        endpoint_power(left_spacing, right_spacing),
        r01_log_change / persistence_log_span,
        r11_log_change / persistence_log_span,
    )
    _require_finite_derived("effective population-kernel powers", powers)
    return Chapter5WLCPopulationKernelEffectivePowers(
        left_persistence_length=left_persistence,
        right_persistence_length=right_persistence,
        left_tail_gap=left_tau,
        right_tail_gap=right_tau,
        left_top_two_even_spacing=left_spacing,
        right_top_two_even_spacing=right_spacing,
        left_r01=left_r01,
        right_r01=right_r01,
        left_r11=left_r11,
        right_r11=right_r11,
        tail_gap_power=float(powers[0]),
        top_two_even_spacing_power=float(powers[1]),
        r01_power=float(powers[2]),
        r11_power=float(powers[3]),
        evidence_label="numerical_evidence_from_actual_endpoints",
    )


def _retained_mode_triangle_bound(
    transformed: np.ndarray,
    projections: np.ndarray,
    masses: np.ndarray,
    divided: np.ndarray,
    dominant: int,
    unscaled_molecular_density: float,
) -> float:
    excited = np.arange(dominant)
    dominant_excited = 2.0 * abs(projections[dominant]) * np.sum(
        np.abs(projections[excited] * divided[dominant, excited])
        * np.linalg.norm(transformed[:, dominant, excited], axis=0)
    )
    excited_diagonal = np.sum(
        np.abs(projections[excited] ** 2 * masses[excited])
        * np.linalg.norm(
            transformed[:, excited, excited]
            - transformed[:, dominant, dominant, None],
            axis=0,
        )
    )
    excited_excited = 0.0
    for left in excited:
        for right in range(left + 1, dominant):
            excited_excited += (
                2.0
                * abs(
                    projections[left]
                    * projections[right]
                    * divided[left, right]
                )
                * np.linalg.norm(transformed[:, left, right])
            )
    return float(
        (dominant_excited + excited_diagonal + excited_excited)
        / unscaled_molecular_density
    )


def _validate_sources(
    propagator: Chapter5WLCPropagatorState,
    spectral_population: Chapter5WLCSpectralPopulation,
    lambda_effective: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if not isinstance(propagator, Chapter5WLCPropagatorState):
        raise TypeError("propagator must be a Chapter5WLCPropagatorState")
    if not isinstance(spectral_population, Chapter5WLCSpectralPopulation):
        raise TypeError("spectral_population must be a Chapter5WLCSpectralPopulation")
    if isinstance(lambda_effective, (bool, np.bool_)) or not isinstance(
        lambda_effective,
        (Real, np.floating),
    ):
        raise TypeError("lambda_effective must be a real scalar")
    if not np.isfinite(lambda_effective):
        raise ValueError("lambda_effective must be finite")

    eigenvalues = np.asarray(propagator.eigenvalues, dtype=float)
    eigenvectors = np.asarray(propagator.eigenvectors, dtype=float)
    if eigenvalues.ndim != 1 or len(eigenvalues) < 2:
        raise ValueError("propagator must contain a dominant and an excited state")
    state_count = len(eigenvalues)
    if eigenvectors.shape != (state_count, state_count):
        raise ValueError("propagator eigenvectors have the wrong shape")
    if np.any(~np.isfinite(eigenvalues)) or np.any(~np.isfinite(eigenvectors)):
        raise ValueError("propagator eigensystem must be finite")
    if np.any(np.diff(eigenvalues) < 0.0):
        raise ValueError("propagator eigenvalues must use np.linalg.eigh ordering")

    gaunt_tensors = np.asarray(propagator.basis.gaunt_tensors, dtype=float)
    mode_count = len(propagator.basis.degrees)
    if gaunt_tensors.shape != (mode_count, state_count, state_count):
        raise ValueError("basis Gaunt tensors have the wrong shape")
    if np.any(~np.isfinite(gaunt_tensors)):
        raise ValueError("basis Gaunt tensors must be finite")
    if len(propagator.field_coefficients) != mode_count - 1:
        raise ValueError("propagator field coefficients have the wrong shape")

    if (
        isinstance(spectral_population.minimum_length, (bool, np.bool_))
        or not isinstance(spectral_population.minimum_length, (int, np.integer))
        or spectral_population.minimum_length < 1
    ):
        raise ValueError("spectral_population minimum_length must be positive")
    if (
        not np.isfinite(spectral_population.molecular_density)
        or spectral_population.molecular_density <= 0.0
    ):
        raise ValueError(
            "spectral_population molecular_density must be finite and positive"
        )
    population_coefficients = np.asarray(
        spectral_population.total_segment_odf_coefficients,
        dtype=float,
    )
    if population_coefficients.shape != (mode_count,):
        raise ValueError("spectral_population coefficients have the wrong shape")
    if np.any(~np.isfinite(population_coefficients)):
        raise ValueError("spectral_population coefficients must be finite")

    exponents = eigenvalues - float(lambda_effective)
    if np.any(~np.isfinite(exponents)) or np.any(exponents >= 0.0):
        raise ValueError("the annealed WLC spectrum must be finite and normalizable")
    return exponents, population_coefficients, state_count, mode_count


def evaluate_chapter5_wlc_population_remainder(
    propagator: Chapter5WLCPropagatorState,
    spectral_population: Chapter5WLCSpectralPopulation,
    lambda_effective: float,
) -> Chapter5WLCPopulationRemainder:
    """Decompose every retained population coefficient into exact blocks."""

    exponents, population_coefficients, state_count, mode_count = _validate_sources(
        propagator,
        spectral_population,
        lambda_effective,
    )
    eigenvalues = np.asarray(propagator.eigenvalues, dtype=float)
    eigenvectors = np.asarray(propagator.eigenvectors, dtype=float)
    dominant = state_count - 1
    excited = np.arange(dominant)

    with np.errstate(over="ignore", invalid="ignore"):
        top_two_spacing = float(eigenvalues[-1] - eigenvalues[-2])
    dominant_tolerance = _gap_tolerance(eigenvalues[-1], eigenvalues[-2])
    _require_finite_derived("top-two spacing", top_two_spacing)
    _require_finite_derived("dominant gap tolerance", dominant_tolerance)
    if top_two_spacing <= dominant_tolerance:
        raise ValueError("the dominant even-sector eigenstate is unresolved")

    if len(excited) < 2:
        minimum_excited_spacing = None
        minimum_excited_tolerance = None
        minimum_excited_scaled_gap_ratio = None
        near_degenerate_excited = False
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            excited_spacings = np.diff(eigenvalues[:-1])
        _require_finite_derived("excited-state spacings", excited_spacings)
        minimum_index = int(np.argmin(excited_spacings))
        minimum_excited_spacing = float(excited_spacings[minimum_index])
        minimum_excited_tolerance = _gap_tolerance(
            eigenvalues[minimum_index + 1],
            eigenvalues[minimum_index],
        )
        _require_finite_derived(
            "minimum excited-state spacing",
            minimum_excited_spacing,
        )
        _require_finite_derived(
            "minimum excited-state spacing tolerance",
            minimum_excited_tolerance,
        )
        excited_tolerances = np.array(
            [
                _gap_tolerance(eigenvalues[index + 1], eigenvalues[index])
                for index in range(len(excited_spacings))
            ]
        )
        minimum_excited_scaled_gap_ratio = float(
            np.min(excited_spacings / excited_tolerances)
        )
        _require_finite_derived(
            "minimum scale-normalized excited-state gap",
            minimum_excited_scaled_gap_ratio,
        )
        near_degenerate_excited = minimum_excited_scaled_gap_ratio <= 1.0

    _, masses, _ = spectral_geometric_moments(
        exponents,
        int(spectral_population.minimum_length),
    )
    divided = spectral_geometric_divided_difference(
        exponents,
        int(spectral_population.minimum_length),
    )
    _require_finite_derived("spectral masses", masses)
    _require_finite_derived("spectral divided differences", divided)
    projections = eigenvectors[0, :]
    with np.errstate(over="ignore", invalid="ignore"):
        unscaled_molecular_density = float(np.dot(projections**2, masses))
    if not np.isfinite(unscaled_molecular_density) or unscaled_molecular_density <= 0.0:
        raise ValueError("the unscaled spectral molecular normalization is invalid")
    common_prefactor = (
        float(spectral_population.molecular_density) / unscaled_molecular_density
    )
    _require_finite_derived("common population prefactor", common_prefactor)

    with np.errstate(over="ignore", invalid="ignore"):
        transformed = np.array(
            [
                eigenvectors.T @ tensor @ eigenvectors
                for tensor in propagator.basis.gaunt_tensors
            ],
            dtype=float,
        )
    _require_finite_derived("transformed Gaunt blocks", transformed)
    dominant_coefficients = transformed[:, dominant, dominant]
    with np.errstate(over="ignore", invalid="ignore"):
        dominant_excited_modes = (
            2.0
            * common_prefactor
            * projections[dominant]
            * np.einsum(
                "a,a,ka->k",
                projections[excited],
                divided[dominant, excited],
                transformed[:, dominant, excited],
                optimize=True,
            )
        )
        excited_diagonal_modes = common_prefactor * np.einsum(
            "a,a,ka->k",
            projections[excited] ** 2,
            masses[excited],
            transformed[:, excited, excited] - dominant_coefficients[:, None],
            optimize=True,
        )
        excited_excited_cross_modes = np.zeros(mode_count, dtype=float)
        for left in excited:
            for right in range(left + 1, dominant):
                excited_excited_cross_modes += (
                    2.0
                    * common_prefactor
                    * projections[left]
                    * projections[right]
                    * divided[left, right]
                    * transformed[:, left, right]
                )
    _require_finite_derived("dominant coefficients", dominant_coefficients)
    _require_finite_derived(
        "dominant-excited block numerator",
        dominant_excited_modes,
    )
    _require_finite_derived(
        "excited-diagonal block numerator",
        excited_diagonal_modes,
    )
    _require_finite_derived(
        "excited-excited block numerator",
        excited_excited_cross_modes,
    )

    molecular_density = float(spectral_population.molecular_density)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        dominant_excited_cross = dominant_excited_modes / molecular_density
        excited_diagonal = excited_diagonal_modes / molecular_density
        excited_excited_cross = excited_excited_cross_modes / molecular_density
        remainder = (
            dominant_excited_cross + excited_diagonal + excited_excited_cross
        )
        reconstructed = dominant_coefficients + remainder
        reconstruction_defects = reconstructed - population_coefficients
    for name, values in (
        ("dominant-excited block", dominant_excited_cross),
        ("excited-diagonal block", excited_diagonal),
        ("excited-excited block", excited_excited_cross),
        ("remainder coefficients", remainder),
        ("reconstructed coefficients", reconstructed),
        ("reconstruction defects", reconstruction_defects),
    ):
        _require_finite_derived(name, values)

    with np.errstate(over="ignore", invalid="ignore"):
        remainder_norm = float(np.linalg.norm(remainder))
        triangle_bound = _retained_mode_triangle_bound(
            transformed,
            projections,
            masses,
            divided,
            dominant,
            unscaled_molecular_density,
        )
        reconstruction_defect_norm = float(np.linalg.norm(reconstruction_defects))
        max_abs_reconstruction_defect = float(
            np.max(np.abs(reconstruction_defects))
        )
        t0_tensor = np.asarray(propagator.basis.gaunt_tensors[0], dtype=float)
        try:
            t0_norm = float(np.linalg.norm(t0_tensor, ord=2))
            t0_identity_defect = float(
                np.linalg.norm(t0_tensor - np.eye(state_count), ord=2)
            )
        except np.linalg.LinAlgError as error:
            raise ValueError("derived T0 norms must be finite") from error
        p0_coefficient_defect = float(abs(population_coefficients[0] - 1.0))
        reconstructed_p0_defect = float(abs(reconstructed[0] - 1.0))
    for name, value in (
        ("remainder norm", remainder_norm),
        ("triangle bound", triangle_bound),
        ("reconstruction defect norm", reconstruction_defect_norm),
        ("maximum reconstruction defect", max_abs_reconstruction_defect),
        ("T0 norm", t0_norm),
        ("T0 identity defect", t0_identity_defect),
        ("P0 coefficient defect", p0_coefficient_defect),
        ("reconstructed P0 defect", reconstructed_p0_defect),
    ):
        _require_finite_derived(name, value)

    eps = np.finfo(float).eps
    with np.errstate(over="ignore", invalid="ignore"):
        t0_budget = float(
            256.0
            * eps
            * max(1, state_count**3)
            * max(1.0, t0_norm)
        )
        coefficient_budget = float(
            256.0
            * eps
            * max(1, mode_count * state_count**2)
            * max(
                1.0,
                np.linalg.norm(population_coefficients),
                np.linalg.norm(reconstructed),
                np.linalg.norm(dominant_coefficients),
            )
        )
        triangle_allowance = float(
            256.0
            * eps
            * max(1, mode_count * state_count**2)
            * max(
                1.0,
                np.linalg.norm(population_coefficients),
                np.linalg.norm(dominant_coefficients),
                triangle_bound,
            )
        )
    for name, value in (
        ("T0 budget", t0_budget),
        ("coefficient budget", coefficient_budget),
        ("triangle allowance", triangle_allowance),
    ):
        _require_finite_derived(name, value)
    with np.errstate(over="ignore", invalid="ignore"):
        triangle_threshold = triangle_bound + triangle_allowance
    _require_finite_derived("triangle comparison threshold", triangle_threshold)

    if t0_identity_defect > t0_budget:
        raise ValueError("T0 identity defect exceeds T0_budget")
    if p0_coefficient_defect > coefficient_budget:
        raise ValueError("P0 coefficient defect exceeds coefficient_budget")
    if reconstruction_defect_norm > coefficient_budget:
        raise ValueError("reconstruction defect exceeds coefficient_budget")
    if remainder_norm > triangle_threshold:
        raise ValueError("remainder norm exceeds triangle_bound + triangle_allowance")

    # This evaluator raises on numerical non-closure, so only the final two
    # summary-precedence states apply at this layer.
    status = "near_degenerate" if near_degenerate_excited else "closed"
    return Chapter5WLCPopulationRemainder(
        source_state_count=state_count,
        source_mode_count=mode_count,
        dominant_index=dominant,
        dominant_projection=float(projections[dominant]),
        tail_gap=float(-exponents[dominant]),
        top_two_even_spacing=top_two_spacing,
        dominant_gap_tolerance=dominant_tolerance,
        minimum_excited_spacing=minimum_excited_spacing,
        minimum_excited_spacing_tolerance=minimum_excited_tolerance,
        minimum_excited_scaled_gap_ratio=minimum_excited_scaled_gap_ratio,
        near_degenerate_excited_subspace=near_degenerate_excited,
        dominant_coefficients=_readonly(dominant_coefficients),
        dominant_excited_cross=_readonly(dominant_excited_cross),
        excited_diagonal=_readonly(excited_diagonal),
        excited_excited_cross=_readonly(excited_excited_cross),
        remainder_coefficients=_readonly(remainder),
        reconstructed_coefficients=_readonly(reconstructed),
        population_coefficients=_readonly(population_coefficients),
        reconstruction_defects=_readonly(reconstruction_defects),
        max_abs_reconstruction_defect=max_abs_reconstruction_defect,
        reconstruction_defect_norm=reconstruction_defect_norm,
        remainder_norm=remainder_norm,
        triangle_bound=triangle_bound,
        t0_identity_defect=t0_identity_defect,
        t0_budget=t0_budget,
        p0_coefficient_defect=p0_coefficient_defect,
        reconstructed_p0_defect=reconstructed_p0_defect,
        coefficient_budget=coefficient_budget,
        triangle_allowance=triangle_allowance,
        status=status,
    )
