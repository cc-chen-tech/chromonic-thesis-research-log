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
    t0_identity_defect: float
    p0_coefficient_defect: float
    reconstructed_p0_defect: float
    status: str


def _gap_tolerance(left: float, right: float) -> float:
    return float(
        64.0 * np.finfo(float).eps * max(1.0, abs(float(left)), abs(float(right)))
    )


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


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

    top_two_spacing = float(eigenvalues[-1] - eigenvalues[-2])
    dominant_tolerance = _gap_tolerance(eigenvalues[-1], eigenvalues[-2])
    if top_two_spacing <= dominant_tolerance:
        raise ValueError("the dominant even-sector eigenstate is unresolved")

    if len(excited) < 2:
        minimum_excited_spacing = None
        minimum_excited_tolerance = None
        near_degenerate_excited = False
    else:
        excited_spacings = np.diff(eigenvalues[:-1])
        minimum_index = int(np.argmin(excited_spacings))
        minimum_excited_spacing = float(excited_spacings[minimum_index])
        minimum_excited_tolerance = _gap_tolerance(
            eigenvalues[minimum_index + 1],
            eigenvalues[minimum_index],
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
    projections = eigenvectors[0, :]
    unscaled_molecular_density = float(np.dot(projections**2, masses))
    if not np.isfinite(unscaled_molecular_density) or unscaled_molecular_density <= 0.0:
        raise ValueError("the unscaled spectral molecular normalization is invalid")
    common_prefactor = (
        float(spectral_population.molecular_density) / unscaled_molecular_density
    )

    transformed = np.array(
        [
            eigenvectors.T @ tensor @ eigenvectors
            for tensor in propagator.basis.gaunt_tensors
        ],
        dtype=float,
    )
    dominant_coefficients = transformed[:, dominant, dominant]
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

    molecular_density = float(spectral_population.molecular_density)
    dominant_excited_cross = dominant_excited_modes / molecular_density
    excited_diagonal = excited_diagonal_modes / molecular_density
    excited_excited_cross = excited_excited_cross_modes / molecular_density
    remainder = dominant_excited_cross + excited_diagonal + excited_excited_cross
    reconstructed = dominant_coefficients + remainder
    reconstruction_defects = reconstructed - population_coefficients

    t0_identity_defect = float(
        np.linalg.norm(
            np.asarray(propagator.basis.gaunt_tensors[0], dtype=float)
            - np.eye(state_count),
            ord=2,
        )
    )
    status = (
        "near_degenerate_excited_subspace"
        if near_degenerate_excited
        else "exact_population_remainder_decomposed"
    )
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
        max_abs_reconstruction_defect=float(np.max(np.abs(reconstruction_defects))),
        t0_identity_defect=t0_identity_defect,
        p0_coefficient_defect=float(abs(population_coefficients[0] - 1.0)),
        reconstructed_p0_defect=float(abs(reconstructed[0] - 1.0)),
        status=status,
    )
