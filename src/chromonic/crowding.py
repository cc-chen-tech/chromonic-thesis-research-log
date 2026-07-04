"""Solvent and crowding effective-parameter diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
