"""Annealed equilibrium-polymerization closure for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_binodal import (
    Chapter5PhaseFunctionalState,
    evaluate_chapter5_phase_functional,
)
from chromonic.odf import AngularGrid, uniform_odf


@dataclass(frozen=True)
class Chapter5AnnealedIsotropicState:
    """Exact finite-cutoff isotropic equilibrium-polymerization state."""

    functional: Chapter5PhaseFunctionalState
    beta_lambda_1: float
    geometric_ratio: float
    reaction_residuals: np.ndarray
    molecular_density_residual: float
    tail_exponent: float
    tail_normalizability_status: str


def _solve_finite_geometric_ratio(
    molecular_density: float,
    lengths: np.ndarray,
    beta_stacking_energy: float,
    tolerance: float = 1e-13,
) -> float:
    def residual(log_ratio: float) -> float:
        terms = np.exp(
            np.clip(
                -beta_stacking_energy + log_ratio * lengths,
                -745.0,
                700.0,
            )
        )
        return float(np.dot(lengths, terms) - molecular_density)

    lower = -80.0
    upper = 0.0
    while residual(upper) < 0.0:
        upper += 2.0
        if upper > 700.0 / float(lengths[-1]):
            raise RuntimeError("could not bracket annealed isotropic ratio")
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        value = residual(midpoint)
        if abs(value) < tolerance:
            return float(np.exp(midpoint))
        if value > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    return float(np.exp(0.5 * (lower + upper)))


def evaluate_chapter5_annealed_isotropic_state(
    grid: AngularGrid,
    molecular_density: float,
    length_cutoff: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int = 192,
) -> Chapter5AnnealedIsotropicState:
    """Evaluate the finite-cutoff isotropic branch at fixed molecular density."""

    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if length_cutoff < 1:
        raise ValueError("length_cutoff must be at least 1")
    lengths = np.arange(1, length_cutoff + 1, dtype=float)
    ratio = _solve_finite_geometric_ratio(
        molecular_density=molecular_density,
        lengths=lengths,
        beta_stacking_energy=beta * stacking_energy,
    )
    h0 = np.pi / 4.0
    beta_lambda = (
        -np.log(ratio)
        - 2.0 * excluded_volume_scale * molecular_density * h0
    )
    densities = np.exp(-beta * stacking_energy) * ratio**lengths
    distributions = np.vstack([uniform_odf(grid) for _ in lengths])
    functional = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=distributions,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    reaction = functional.aggregate_chemical_potentials + beta_lambda * lengths
    mass_residual = float(np.dot(lengths, densities) - molecular_density)
    tail_exponent = float(np.log(ratio))
    tail_status = (
        "annealed_tail_normalizable"
        if tail_exponent < 0.0
        else "annealed_tail_non_normalizable"
    )
    return Chapter5AnnealedIsotropicState(
        functional=functional,
        beta_lambda_1=float(beta_lambda),
        geometric_ratio=float(ratio),
        reaction_residuals=reaction,
        molecular_density_residual=mass_residual,
        tail_exponent=tail_exponent,
        tail_normalizability_status=tail_status,
    )
