"""Semiflexible Gaussian closure for the annealed Chapter 5 theory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import AngularGrid, normalize_odf


GAUSSIAN_PAIR_COEFFICIENT = float(np.sqrt(np.pi / 2.0))


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleState:
    """One evaluation of the semiflexible Gaussian free-energy ledger."""

    lengths: np.ndarray
    aggregate_densities: np.ndarray
    alignment_parameters: np.ndarray
    molecular_density: float
    aggregate_density: float
    mean_length: float
    order_parameters: np.ndarray
    ideal_stacking_free_energy_density: float
    orientational_free_energy_density: float
    flexibility_free_energy_density: float
    excluded_free_energy_density: float
    free_energy_density: float
    aggregate_chemical_potentials: np.ndarray
    osmotic_pressure: float
    alignment_residuals: np.ndarray
    terminal_molecular_weight: float
    minimum_significant_alignment: float
    gaussian_validity_status: str


def _validated_semiflexible_inputs(
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    alignment_parameters: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, dtype=float)
    densities = np.asarray(aggregate_densities, dtype=float)
    alignments = np.asarray(alignment_parameters, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if densities.shape != lengths.shape or alignments.shape != lengths.shape:
        raise ValueError("density and alignment arrays must match lengths")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(np.diff(lengths) <= 0.0):
        raise ValueError("lengths must be strictly increasing")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")
    if np.any(~np.isfinite(alignments)) or np.any(alignments <= 0.0):
        raise ValueError("alignment_parameters must be finite and positive")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if (
        not np.isfinite(excluded_volume_scale)
        or excluded_volume_scale < 0.0
    ):
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if np.isnan(persistence_length) or persistence_length <= 0.0:
        raise ValueError("persistence_length must be positive or infinity")
    return lengths, densities, alignments


def _classify_gaussian_alignment(minimum_alignment: float) -> str:
    if minimum_alignment >= 10.0:
        return "gaussian_strong_order_valid"
    if minimum_alignment >= 3.0:
        return "gaussian_marginal_requires_wlc_check"
    return "gaussian_invalid_requires_wlc_scft"


def gaussian_odf_on_grid(grid: AngularGrid, alpha: float) -> np.ndarray:
    """Return the normalized strong-order Gaussian ODF on ``mu in [0, 1]``."""

    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive")
    theta = np.arccos(grid.nodes)
    exponent = -0.5 * alpha * theta * theta
    exponent -= float(np.max(exponent))
    return normalize_odf(grid, np.exp(exponent))


def evaluate_chapter5_gaussian_semiflexible_free_energy(
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    alignment_parameters: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5GaussianSemiflexibleState:
    """Evaluate the Wensink-type Gaussian free energy and all derivatives."""

    lengths, densities, alignments = _validated_semiflexible_inputs(
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        alignment_parameters=alignment_parameters,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
    )
    inverse_persistence = (
        0.0 if np.isinf(persistence_length) else 1.0 / persistence_length
    )
    molecular_densities = lengths * densities
    molecular_density = float(np.sum(molecular_densities))
    aggregate_density = float(np.sum(densities))
    pair_averages = GAUSSIAN_PAIR_COEFFICIENT * np.sqrt(
        1.0 / alignments[:, None] + 1.0 / alignments[None, :]
    )

    ideal_stacking = float(
        np.dot(
            densities,
            np.log(densities) - 1.0 + beta * stacking_energy,
        )
    )
    orientational = float(np.dot(densities, np.log(alignments) - 1.0))
    flexibility_per_aggregate = (
        lengths * alignments * inverse_persistence / 4.0
    )
    flexibility = float(np.dot(densities, flexibility_per_aggregate))
    excluded = float(
        excluded_volume_scale
        * np.dot(molecular_densities, pair_averages @ molecular_densities)
    )
    free_energy = ideal_stacking + orientational + flexibility + excluded

    chemical_potentials = (
        np.log(densities)
        + beta * stacking_energy
        + np.log(alignments)
        - 1.0
        + flexibility_per_aggregate
        + 2.0
        * excluded_volume_scale
        * lengths
        * (pair_averages @ molecular_densities)
    )
    ratio_matrix = 1.0 + alignments[:, None] / alignments[None, :]
    alignment_residuals = (
        np.sqrt(alignments)
        + lengths * alignments**1.5 * inverse_persistence / 4.0
        - excluded_volume_scale
        * GAUSSIAN_PAIR_COEFFICIENT
        * lengths
        * (ratio_matrix**-0.5 @ molecular_densities)
    )

    molecular_weights = molecular_densities / molecular_density
    significant = molecular_weights >= 1e-4
    minimum_alignment = float(np.min(alignments[significant]))
    return Chapter5GaussianSemiflexibleState(
        lengths=lengths.copy(),
        aggregate_densities=densities.copy(),
        alignment_parameters=alignments.copy(),
        molecular_density=molecular_density,
        aggregate_density=aggregate_density,
        mean_length=molecular_density / aggregate_density,
        order_parameters=1.0 - 3.0 / alignments,
        ideal_stacking_free_energy_density=ideal_stacking,
        orientational_free_energy_density=orientational,
        flexibility_free_energy_density=flexibility,
        excluded_free_energy_density=excluded,
        free_energy_density=free_energy,
        aggregate_chemical_potentials=chemical_potentials,
        osmotic_pressure=aggregate_density + excluded,
        alignment_residuals=alignment_residuals,
        terminal_molecular_weight=float(molecular_weights[-1]),
        minimum_significant_alignment=minimum_alignment,
        gaussian_validity_status=_classify_gaussian_alignment(minimum_alignment),
    )
