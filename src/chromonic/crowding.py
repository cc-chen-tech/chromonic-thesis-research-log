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


@dataclass(frozen=True)
class PositiveNematicPenaltyFit:
    """Positive nematic penalty shape fitted to a target linear slope."""

    kind: str
    amplitude: float
    shape_parameter_name: str
    shape_parameter: float
    target_linear_shift: float
    lengths: np.ndarray
    raw_chemical_potential_shifts: np.ndarray
    gauge_adjusted_chemical_potential_shifts: np.ndarray
    raw_affine_projection: AffineLengthProjection
    gauge_adjusted_affine_projection: AffineLengthProjection


@dataclass(frozen=True)
class PositiveNematicPenaltyCandidate:
    """One positive nematic penalty candidate and its gauge-free curvature."""

    fit: PositiveNematicPenaltyFit
    curvature_residual: float


@dataclass(frozen=True)
class PositiveNematicPenaltyScan:
    """Family scan for positive nematic penalty shapes."""

    candidates: tuple[PositiveNematicPenaltyCandidate, ...]
    best: PositiveNematicPenaltyCandidate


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


def _validate_penalty_fit_inputs(
    lengths: np.ndarray,
    target_linear_shift: float,
    unit_shape: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    lengths = np.asarray(lengths, dtype=float)
    target = float(target_linear_shift)
    unit_shape = np.asarray(unit_shape, dtype=float)
    if lengths.ndim != 1 or len(lengths) < 2:
        raise ValueError("lengths must contain at least two one-dimensional entries")
    if unit_shape.shape != lengths.shape:
        raise ValueError("unit_shape must match lengths")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if not np.all(np.isfinite(unit_shape)) or np.any(unit_shape <= 0.0):
        raise ValueError("unit_shape must be finite and positive")
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target_linear_shift must be finite and positive")
    return lengths, target, unit_shape


def _fit_positive_nematic_penalty_shape(
    lengths: np.ndarray,
    target_linear_shift: float,
    unit_shape: np.ndarray,
    kind: str,
    shape_parameter_name: str,
    shape_parameter: float,
) -> PositiveNematicPenaltyFit:
    lengths, target, unit_shape = _validate_penalty_fit_inputs(
        lengths,
        target_linear_shift,
        unit_shape,
    )
    unit_projection = affine_length_projection(lengths, unit_shape)
    linear_response = unit_projection.coefficients[1]
    if linear_response <= 0.0:
        raise ValueError("penalty shape has zero linear response")

    amplitude = target / linear_response
    raw_shifts = amplitude * unit_shape
    raw_projection = affine_length_projection(lengths, raw_shifts)
    gauge_adjusted_shifts = raw_shifts - raw_projection.coefficients[0]
    gauge_adjusted_projection = affine_length_projection(lengths, gauge_adjusted_shifts)
    return PositiveNematicPenaltyFit(
        kind=kind,
        amplitude=float(amplitude),
        shape_parameter_name=shape_parameter_name,
        shape_parameter=float(shape_parameter),
        target_linear_shift=target,
        lengths=lengths.copy(),
        raw_chemical_potential_shifts=raw_shifts,
        gauge_adjusted_chemical_potential_shifts=gauge_adjusted_shifts,
        raw_affine_projection=raw_projection,
        gauge_adjusted_affine_projection=gauge_adjusted_projection,
    )


def fit_linear_nematic_penalty_to_linear_shift(
    lengths: np.ndarray,
    target_linear_shift: float,
) -> PositiveNematicPenaltyFit:
    """Fit a positive `a * l` nematic penalty to a target linear slope."""

    lengths = np.asarray(lengths, dtype=float)
    return _fit_positive_nematic_penalty_shape(
        lengths=lengths,
        target_linear_shift=target_linear_shift,
        unit_shape=lengths,
        kind="linear_nematic_penalty",
        shape_parameter_name="none",
        shape_parameter=np.nan,
    )


def fit_surface_nematic_penalty_to_linear_shift(
    lengths: np.ndarray,
    target_linear_shift: float,
    exponent: float,
) -> PositiveNematicPenaltyFit:
    """Fit a positive sublinear `a * l**p` nematic penalty to a target slope."""

    exponent = float(exponent)
    if not np.isfinite(exponent) or exponent <= 0.0 or exponent >= 1.0:
        raise ValueError("exponent must be finite and satisfy 0 < exponent < 1")
    lengths = np.asarray(lengths, dtype=float)
    return _fit_positive_nematic_penalty_shape(
        lengths=lengths,
        target_linear_shift=target_linear_shift,
        unit_shape=lengths**exponent,
        kind="surface_nematic_penalty",
        shape_parameter_name="exponent",
        shape_parameter=exponent,
    )


def _convert_screened_fit_to_positive_fit(fit: ScreenedNematicPenaltyFit) -> PositiveNematicPenaltyFit:
    return PositiveNematicPenaltyFit(
        kind=fit.kind,
        amplitude=fit.amplitude,
        shape_parameter_name="screening_length",
        shape_parameter=fit.screening_length,
        target_linear_shift=fit.target_linear_shift,
        lengths=fit.lengths.copy(),
        raw_chemical_potential_shifts=fit.raw_chemical_potential_shifts.copy(),
        gauge_adjusted_chemical_potential_shifts=fit.gauge_adjusted_chemical_potential_shifts.copy(),
        raw_affine_projection=fit.raw_affine_projection,
        gauge_adjusted_affine_projection=fit.gauge_adjusted_affine_projection,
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


def scan_positive_nematic_penalty_families(
    lengths: np.ndarray,
    target_linear_shift: float,
    screening_lengths: np.ndarray,
    surface_exponents: np.ndarray,
) -> PositiveNematicPenaltyScan:
    """Compare linear, screened, and surface-like positive nematic penalties."""

    surface_exponents = np.asarray(surface_exponents, dtype=float)
    if surface_exponents.ndim != 1 or len(surface_exponents) == 0:
        raise ValueError("surface_exponents must be a nonempty one-dimensional array")
    if (
        not np.all(np.isfinite(surface_exponents))
        or np.any(surface_exponents <= 0.0)
        or np.any(surface_exponents >= 1.0)
    ):
        raise ValueError("surface_exponents must be finite and satisfy 0 < p < 1")

    candidates = []
    linear_fit = fit_linear_nematic_penalty_to_linear_shift(
        lengths=lengths,
        target_linear_shift=target_linear_shift,
    )
    candidates.append(
        PositiveNematicPenaltyCandidate(
            fit=linear_fit,
            curvature_residual=linear_fit.gauge_adjusted_affine_projection.max_residual,
        )
    )

    screened_scan = scan_screened_nematic_penalty_curvature(
        lengths=lengths,
        target_linear_shift=target_linear_shift,
        screening_lengths=screening_lengths,
    )
    for screened_candidate in screened_scan.candidates:
        fit = _convert_screened_fit_to_positive_fit(screened_candidate.fit)
        candidates.append(
            PositiveNematicPenaltyCandidate(
                fit=fit,
                curvature_residual=fit.gauge_adjusted_affine_projection.max_residual,
            )
        )

    for exponent in surface_exponents:
        fit = fit_surface_nematic_penalty_to_linear_shift(
            lengths=lengths,
            target_linear_shift=target_linear_shift,
            exponent=float(exponent),
        )
        candidates.append(
            PositiveNematicPenaltyCandidate(
                fit=fit,
                curvature_residual=fit.gauge_adjusted_affine_projection.max_residual,
            )
        )

    best = min(candidates, key=lambda candidate: candidate.curvature_residual)
    return PositiveNematicPenaltyScan(candidates=tuple(candidates), best=best)
