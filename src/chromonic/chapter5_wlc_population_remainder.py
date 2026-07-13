"""Exact dominant/excited decomposition of the annealed WLC population."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCPropagatorState
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCSpectralPopulation,
    spectral_geometric_divided_difference,
    spectral_geometric_moments,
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
        near_degenerate_excited = bool(
            np.any(
                excited_spacings
                <= np.array(
                    [
                        _gap_tolerance(eigenvalues[index + 1], eigenvalues[index])
                        for index in range(len(excited_spacings))
                    ]
                )
            )
        )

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
