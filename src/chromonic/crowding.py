"""Solvent and crowding effective-parameter diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.aggregate_corrections import AffineLengthProjection, affine_length_projection


@dataclass(frozen=True)
class FloryHugginsChiDiagnostic:
    """Phase-separation diagnostic for a Flory-Huggins crowding parameter."""

    chi_eff: float
    solute_lattice_sites: float
    solvent_lattice_sites: float
    chi_critical: float
    chi_app: float
    phase_separation_margin: float

    @property
    def is_phase_separating(self) -> bool:
        return self.phase_separation_margin > 0.0


@dataclass(frozen=True)
class ScreenedNematicPenaltyFit:
    """Screened positive nematic penalty fitted to a target linear slope."""

    kind: str
    amplitude: float
    screening_length: float
    target_linear_shift: float
    lengths: np.ndarray
    raw_chemical_potential_shifts: np.ndarray
    gauge_adjusted_chemical_potential_shifts: np.ndarray
    raw_affine_projection: AffineLengthProjection
    gauge_adjusted_affine_projection: AffineLengthProjection


@dataclass(frozen=True)
class ScreenedNematicPenaltyCandidate:
    """One screened penalty candidate and its gauge-free curvature score."""

    fit: ScreenedNematicPenaltyFit
    curvature_residual: float


@dataclass(frozen=True)
class ScreenedNematicPenaltyScan:
    """Screening-length scan for positive nematic penalty shapes."""

    candidates: tuple[ScreenedNematicPenaltyCandidate, ...]
    best: ScreenedNematicPenaltyCandidate


def _validate_lattice_sites(solute_lattice_sites: float, solvent_lattice_sites: float) -> tuple[float, float]:
    solute = float(solute_lattice_sites)
    solvent = float(solvent_lattice_sites)
    if not np.isfinite(solute) or solute <= 0.0:
        raise ValueError("solute lattice sites must be finite and positive")
    if not np.isfinite(solvent) or solvent <= 0.0:
        raise ValueError("solvent lattice sites must be finite and positive")
    return solute, solvent


def flory_huggins_chi_critical(solute_lattice_sites: float, solvent_lattice_sites: float) -> float:
    """Return the exact Flory-Huggins critical chi for two lattice sizes."""

    solute, solvent = _validate_lattice_sites(solute_lattice_sites, solvent_lattice_sites)
    return float(0.5 * (1.0 / np.sqrt(solute) + 1.0 / np.sqrt(solvent)) ** 2)


def flory_huggins_chi_app(solute_lattice_sites: float) -> float:
    """Return the large-solute approximation used by Mrad et al. for N2 = 1."""

    solute, _ = _validate_lattice_sites(solute_lattice_sites, 1.0)
    return float(0.5 + 1.0 / np.sqrt(solute))


def diagnose_flory_huggins_chi(
    chi_eff: float,
    solute_lattice_sites: float,
    solvent_lattice_sites: float = 1.0,
) -> FloryHugginsChiDiagnostic:
    """Compare an effective crowding chi against the phase-separation threshold."""

    chi = float(chi_eff)
    if not np.isfinite(chi):
        raise ValueError("chi_eff must be finite")
    solute, solvent = _validate_lattice_sites(solute_lattice_sites, solvent_lattice_sites)
    chi_critical = flory_huggins_chi_critical(solute, solvent)
    return FloryHugginsChiDiagnostic(
        chi_eff=chi,
        solute_lattice_sites=solute,
        solvent_lattice_sites=solvent,
        chi_critical=chi_critical,
        chi_app=flory_huggins_chi_app(solute) if solvent == 1.0 else np.nan,
        phase_separation_margin=chi - chi_critical,
    )


def fit_screened_nematic_penalty_to_linear_shift(
    lengths: np.ndarray,
    target_linear_shift: float,
    screening_length: float,
) -> ScreenedNematicPenaltyFit:
    """Fit `a * (1 - exp[-l / l_s])` to a positive linear penalty target."""

    lengths = np.asarray(lengths, dtype=float)
    target = float(target_linear_shift)
    screening_length = float(screening_length)
    if lengths.ndim != 1 or len(lengths) < 2:
        raise ValueError("lengths must contain at least two one-dimensional entries")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target_linear_shift must be finite and positive")
    if not np.isfinite(screening_length) or screening_length <= 0.0:
        raise ValueError("screening_length must be finite and positive")

    unit_shape = 1.0 - np.exp(-lengths / screening_length)
    unit_projection = affine_length_projection(lengths, unit_shape)
    linear_response = unit_projection.coefficients[1]
    if linear_response <= 0.0:
        raise ValueError("screened penalty has zero linear response")

    amplitude = target / linear_response
    raw_shifts = amplitude * unit_shape
    raw_projection = affine_length_projection(lengths, raw_shifts)
    gauge_adjusted_shifts = raw_shifts - raw_projection.coefficients[0]
    gauge_adjusted_projection = affine_length_projection(lengths, gauge_adjusted_shifts)
    return ScreenedNematicPenaltyFit(
        kind="screened_nematic_penalty",
        amplitude=float(amplitude),
        screening_length=screening_length,
        target_linear_shift=target,
        lengths=lengths.copy(),
        raw_chemical_potential_shifts=raw_shifts,
        gauge_adjusted_chemical_potential_shifts=gauge_adjusted_shifts,
        raw_affine_projection=raw_projection,
        gauge_adjusted_affine_projection=gauge_adjusted_projection,
    )


def scan_screened_nematic_penalty_curvature(
    lengths: np.ndarray,
    target_linear_shift: float,
    screening_lengths: np.ndarray,
) -> ScreenedNematicPenaltyScan:
    """Scan screened positive penalties and select the smallest curvature."""

    screening_lengths = np.asarray(screening_lengths, dtype=float)
    if screening_lengths.ndim != 1 or len(screening_lengths) == 0:
        raise ValueError("screening_lengths must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(screening_lengths)) or np.any(screening_lengths <= 0.0):
        raise ValueError("screening_lengths must be finite and positive")

    candidates = []
    for screening_length in screening_lengths:
        fit = fit_screened_nematic_penalty_to_linear_shift(
            lengths=lengths,
            target_linear_shift=target_linear_shift,
            screening_length=float(screening_length),
        )
        candidates.append(
            ScreenedNematicPenaltyCandidate(
                fit=fit,
                curvature_residual=fit.gauge_adjusted_affine_projection.max_residual,
            )
        )

    best = min(candidates, key=lambda candidate: candidate.curvature_residual)
    return ScreenedNematicPenaltyScan(candidates=tuple(candidates), best=best)
