"""Exact aggregate-length closure for the finite-modal annealed WLC model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCPropagatorState


@dataclass(frozen=True)
class Chapter5WLCSpectralPopulation:
    """Exact population moments for all integer lengths above one cutoff."""

    minimum_length: int
    aggregate_density: float
    molecular_density: float
    second_length_moment: float
    molecular_mode_densities: np.ndarray
    total_segment_odf_coefficients: np.ndarray
    dominant_ratio: float
    tail_exponent: float


def _spectral_geometric_moments(
    exponents: np.ndarray,
    minimum_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ratios = np.exp(exponents)
    denominator = -np.expm1(exponents)
    powers = ratios**minimum_length
    counts = powers / denominator
    masses = (
        powers
        * (minimum_length - (minimum_length - 1.0) * ratios)
        / denominator**2
    )
    second = (
        powers
        * (
            minimum_length**2
            + (-2.0 * minimum_length**2 + 2.0 * minimum_length + 1.0)
            * ratios
            + (minimum_length - 1.0) ** 2 * ratios**2
        )
        / denominator**3
    )
    return counts, masses, second


def evaluate_chapter5_wlc_spectral_population(
    propagator: Chapter5WLCPropagatorState,
    lambda_effective: float,
    beta: float,
    stacking_energy: float,
    minimum_length: int = 1,
) -> Chapter5WLCSpectralPopulation:
    """Sum the exact finite-modal annealed population for ``n >= m``."""

    if isinstance(minimum_length, (bool, np.bool_)) or not isinstance(
        minimum_length, (int, np.integer)
    ):
        raise TypeError("minimum_length must be an integer")
    if minimum_length < 1:
        raise ValueError("minimum_length must be positive")
    if not np.isfinite(lambda_effective):
        raise ValueError("lambda_effective must be finite")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")

    exponents = propagator.eigenvalues - float(lambda_effective)
    dominant_exponent = float(np.max(exponents))
    if dominant_exponent >= 0.0:
        raise ValueError("the annealed WLC spectrum must be normalizable")
    counts, masses, second = _spectral_geometric_moments(
        exponents,
        int(minimum_length),
    )
    prefactor = float(np.exp(-beta * stacking_energy))
    projections = propagator.eigenvectors[0, :]
    projection_weights = projections**2
    aggregate_density = float(prefactor * np.dot(projection_weights, counts))
    molecular_density = float(prefactor * np.dot(projection_weights, masses))
    second_moment = float(prefactor * np.dot(projection_weights, second))
    if molecular_density <= 0.0 or not np.isfinite(molecular_density):
        raise ValueError("the spectral molecular population underflowed")

    gaps = exponents[:, None] - exponents[None, :]
    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(exponents[:, None]),
            np.abs(exponents[None, :]),
        ),
    )
    near = np.abs(gaps) <= 1e-11 * scale
    divided = np.empty_like(gaps)
    numerator = counts[:, None] - counts[None, :]
    np.divide(numerator, gaps, out=divided, where=~near)
    midpoint = 0.5 * (exponents[:, None] + exponents[None, :])
    _, midpoint_masses, _ = _spectral_geometric_moments(
        midpoint[near],
        int(minimum_length),
    )
    divided[near] = midpoint_masses

    molecular_modes = np.empty(len(propagator.basis.degrees), dtype=float)
    for mode, tensor in enumerate(propagator.basis.gaunt_tensors):
        transformed = propagator.eigenvectors.T @ tensor @ propagator.eigenvectors
        molecular_modes[mode] = prefactor * np.einsum(
            "i,j,ij,ij->",
            projections,
            projections,
            divided,
            transformed,
            optimize=True,
        )
    if not np.isclose(
        molecular_modes[0],
        molecular_density,
        rtol=2e-12,
        atol=2e-14,
    ):
        raise RuntimeError("the spectral P0 mass identity did not close")
    return Chapter5WLCSpectralPopulation(
        minimum_length=int(minimum_length),
        aggregate_density=aggregate_density,
        molecular_density=molecular_density,
        second_length_moment=second_moment,
        molecular_mode_densities=molecular_modes,
        total_segment_odf_coefficients=molecular_modes / molecular_density,
        dominant_ratio=float(np.exp(dominant_exponent)),
        tail_exponent=dominant_exponent,
    )
