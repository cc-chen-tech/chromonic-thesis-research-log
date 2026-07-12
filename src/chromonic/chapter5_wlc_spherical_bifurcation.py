"""Full-sphere WLC Onsager-Maier-Saupe isotropic bifurcation theory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc_bifurcation import (
    Chapter5WLCBifurcationState,
    Chapter5WLCSpinodal,
    chapter5_wlc_high_stiffness_spinodal,
    chapter5_wlc_rigid_spinodal,
    evaluate_chapter5_wlc_bifurcation,
    solve_chapter5_wlc_infinite_spinodal,
)


@dataclass(frozen=True)
class Chapter5WLCSphericalSpectrum:
    """Complete `(l,m)` spectrum of the annealed isotropic WLC residual."""

    axisymmetric_state: Chapter5WLCBifurcationState
    excluded_volume_scale: float
    maier_saupe_strength: float
    effective_excluded_volume_scale: float
    degree_degeneracies: np.ndarray
    degree_onsager_gains: np.ndarray
    degree_meanfield_gains: np.ndarray
    degree_total_gains: np.ndarray
    degree_residual_eigenvalues: np.ndarray
    mode_degrees: np.ndarray
    mode_orders: np.ndarray
    mode_onsager_eigenvalues: np.ndarray
    mode_susceptibility_densities: np.ndarray
    mode_onsager_gains: np.ndarray
    mode_meanfield_gains: np.ndarray
    mode_total_gains: np.ndarray
    mode_residual_eigenvalues: np.ndarray
    leading_degree: int
    leading_degeneracy: int


@dataclass(frozen=True)
class Chapter5WLCUnifiedSpinodal:
    """Exact `l=2` spinodal with separated Onsager and mean-field gains."""

    source_spinodal: Chapter5WLCSpinodal
    molecular_density: float
    geometric_ratio: float
    mean_length: float
    effective_susceptibility: float
    susceptibility_density: float
    excluded_volume_scale: float
    maier_saupe_strength: float
    effective_excluded_volume_scale: float
    onsager_gain: float
    meanfield_gain: float
    total_gain: float
    spinodal_residual: float
    persistence_length: float


def _nonnegative(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def chapter5_wlc_unified_effective_excluded_volume_scale(
    excluded_volume_scale: float,
    maier_saupe_strength: float,
) -> float:
    """Return the `l=2` Onsager scale equivalent to the unified Hessian."""

    excluded = _nonnegative(
        excluded_volume_scale,
        "excluded_volume_scale",
    )
    strength = _nonnegative(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    if excluded == 0.0 and strength == 0.0:
        raise ValueError("at least one angular interaction must be positive")
    return float(excluded + 16.0 * strength / (5.0 * np.pi))


def evaluate_chapter5_wlc_spherical_spectrum(
    molecular_density: float,
    length_cutoff: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    maier_saupe_strength: float,
    persistence_length: float,
    angular_degrees: tuple[int, ...],
) -> Chapter5WLCSphericalSpectrum:
    """Expand the exact degree spectrum over all real spherical harmonics."""

    effective = chapter5_wlc_unified_effective_excluded_volume_scale(
        excluded_volume_scale,
        maier_saupe_strength,
    )
    excluded = float(excluded_volume_scale)
    strength = float(maier_saupe_strength)
    state = evaluate_chapter5_wlc_bifurcation(
        molecular_density=molecular_density,
        length_cutoff=length_cutoff,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded,
        persistence_length=persistence_length,
        angular_degrees=angular_degrees,
    )
    degrees = state.angular_degrees.astype(int, copy=True)
    degeneracies = 2 * degrees + 1
    susceptibility = state.modal_susceptibility_densities
    onsager_gains = (
        -2.0 * excluded * state.onsager_eigenvalues * susceptibility
    )
    meanfield_gains = np.where(
        degrees == 2,
        strength * susceptibility / 5.0,
        0.0,
    )
    total_gains = onsager_gains + meanfield_gains
    residual_eigenvalues = 1.0 - total_gains
    mode_degrees = np.repeat(degrees, degeneracies)
    mode_orders = np.concatenate(
        [np.arange(-degree, degree + 1, dtype=int) for degree in degrees]
    )
    mode_onsager = np.repeat(state.onsager_eigenvalues, degeneracies)
    mode_susceptibility = np.repeat(susceptibility, degeneracies)
    mode_onsager_gains = np.repeat(onsager_gains, degeneracies)
    mode_meanfield_gains = np.repeat(meanfield_gains, degeneracies)
    mode_total_gains = np.repeat(total_gains, degeneracies)
    mode_residuals = np.repeat(residual_eigenvalues, degeneracies)
    leading_index = int(np.argmax(total_gains))
    return Chapter5WLCSphericalSpectrum(
        axisymmetric_state=state,
        excluded_volume_scale=excluded,
        maier_saupe_strength=strength,
        effective_excluded_volume_scale=effective,
        degree_degeneracies=degeneracies,
        degree_onsager_gains=onsager_gains,
        degree_meanfield_gains=meanfield_gains,
        degree_total_gains=total_gains,
        degree_residual_eigenvalues=residual_eigenvalues,
        mode_degrees=mode_degrees,
        mode_orders=mode_orders,
        mode_onsager_eigenvalues=mode_onsager,
        mode_susceptibility_densities=mode_susceptibility,
        mode_onsager_gains=mode_onsager_gains,
        mode_meanfield_gains=mode_meanfield_gains,
        mode_total_gains=mode_total_gains,
        mode_residual_eigenvalues=mode_residuals,
        leading_degree=int(degrees[leading_index]),
        leading_degeneracy=int(degeneracies[leading_index]),
    )


def _unified_spinodal_from_source(
    source: Chapter5WLCSpinodal,
    excluded_volume_scale: float,
    maier_saupe_strength: float,
    effective_excluded_volume_scale: float,
) -> Chapter5WLCUnifiedSpinodal:
    susceptibility_density = float(
        source.molecular_density * source.effective_susceptibility
    )
    onsager_gain = float(
        np.pi
        * excluded_volume_scale
        * susceptibility_density
        / 16.0
    )
    meanfield_gain = float(
        maier_saupe_strength * susceptibility_density / 5.0
    )
    total_gain = onsager_gain + meanfield_gain
    return Chapter5WLCUnifiedSpinodal(
        source_spinodal=source,
        molecular_density=source.molecular_density,
        geometric_ratio=source.geometric_ratio,
        mean_length=source.mean_length,
        effective_susceptibility=source.effective_susceptibility,
        susceptibility_density=susceptibility_density,
        excluded_volume_scale=excluded_volume_scale,
        maier_saupe_strength=maier_saupe_strength,
        effective_excluded_volume_scale=effective_excluded_volume_scale,
        onsager_gain=onsager_gain,
        meanfield_gain=meanfield_gain,
        total_gain=total_gain,
        spinodal_residual=float(total_gain - 1.0),
        persistence_length=source.persistence_length,
    )


def solve_chapter5_wlc_unified_infinite_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    maier_saupe_strength: float,
    persistence_length: float,
) -> Chapter5WLCUnifiedSpinodal:
    """Solve the exact infinite-support unified `l=2` instability."""

    effective = chapter5_wlc_unified_effective_excluded_volume_scale(
        excluded_volume_scale,
        maier_saupe_strength,
    )
    source = solve_chapter5_wlc_infinite_spinodal(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=effective,
        persistence_length=persistence_length,
    )
    return _unified_spinodal_from_source(
        source,
        float(excluded_volume_scale),
        float(maier_saupe_strength),
        effective,
    )


def chapter5_wlc_unified_rigid_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    maier_saupe_strength: float,
) -> Chapter5WLCUnifiedSpinodal:
    """Return the exact rigid-aggregate unified `l=2` spinodal."""

    effective = chapter5_wlc_unified_effective_excluded_volume_scale(
        excluded_volume_scale,
        maier_saupe_strength,
    )
    source = chapter5_wlc_rigid_spinodal(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=effective,
    )
    return _unified_spinodal_from_source(
        source,
        float(excluded_volume_scale),
        float(maier_saupe_strength),
        effective,
    )


def chapter5_wlc_unified_high_stiffness_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    maier_saupe_strength: float,
    persistence_length: float,
) -> float:
    """Return the unified spinodal through first order in `1/l_p`."""

    effective = chapter5_wlc_unified_effective_excluded_volume_scale(
        excluded_volume_scale,
        maier_saupe_strength,
    )
    return chapter5_wlc_high_stiffness_spinodal(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=effective,
        persistence_length=persistence_length,
    )
