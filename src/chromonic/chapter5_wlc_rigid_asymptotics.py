"""High-persistence boundary-layer theory for the annealed Chapter 5 WLC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCBasis


@dataclass(frozen=True)
class Chapter5WLCPoleGeometry:
    """Value and polar curvature of one nonconstant modal field."""

    minimum_field: float
    pole_curvature: float


@dataclass(frozen=True)
class Chapter5WLCHarmonicLocalization:
    """Leading polar harmonic-oscillator approximation to a WLC field."""

    pole_geometry: Chapter5WLCPoleGeometry
    persistence_length: float
    localization_parameter: float
    spectral_gap: float
    dominant_eigenvalue: float
    dominant_overlap: float
    order_parameter_defect: float
    angular_width: float
    modal_scale: float


@dataclass(frozen=True)
class Chapter5WLCRigidBinodalAsymptote:
    """Leading constants of the singular high-persistence coexistence limit."""

    beta: float
    stacking_energy: float
    excluded_volume_scale: float
    stacking_prefactor: float
    isotropic_molecular_density: float
    isotropic_geometric_ratio: float
    isotropic_mean_length: float
    isotropic_osmotic_pressure: float
    nematic_density_amplitude: float
    localization_amplitude: float
    curvature_amplitude: float
    mean_length_amplitude: float
    tail_gap_amplitude: float
    order_defect_amplitude: float
    modal_scale_amplitude: float


@dataclass(frozen=True)
class Chapter5WLCRigidBinodalScaling:
    """Leading high-persistence prediction at one finite persistence length."""

    persistence_length: float
    isotropic_molecular_density: float
    nematic_molecular_density: float
    nematic_mean_length: float
    tail_gap: float
    order_parameter: float
    order_parameter_defect: float
    localization_parameter: float
    pole_curvature: float
    modal_scale: float
    nematic_osmotic_pressure: float


def chapter5_wlc_pole_field_geometry(
    basis: Chapter5WLCBasis,
    field_coefficients: np.ndarray,
) -> Chapter5WLCPoleGeometry:
    """Evaluate the exact value and ``theta`` curvature at the nematic pole."""

    field = np.asarray(field_coefficients, dtype=float)
    expected = len(basis.degrees) - 1
    if field.shape != (expected,):
        raise ValueError("field_coefficients must contain every nonconstant mode")
    if np.any(~np.isfinite(field)):
        raise ValueError("field_coefficients must be finite")
    degrees = basis.degrees[1:].astype(float)
    pole_values = np.sqrt(2.0 * degrees + 1.0)
    minimum = float(np.dot(field, pole_values))
    curvature = float(
        -0.5
        * np.dot(
            field,
            pole_values * degrees * (degrees + 1.0),
        )
    )
    if not np.isfinite(curvature) or curvature <= 0.0:
        raise ValueError("the polar field curvature must be positive")
    grid_values = np.einsum(
        "i,ij->j",
        field,
        basis.basis_values[1:],
        optimize=False,
    )
    if minimum > float(np.min(grid_values)) + 1e-8 * max(1.0, abs(minimum)):
        raise ValueError("the nematic pole is not the field minimum")
    return Chapter5WLCPoleGeometry(
        minimum_field=minimum,
        pole_curvature=curvature,
    )


def evaluate_chapter5_wlc_harmonic_localization(
    basis: Chapter5WLCBasis,
    field_coefficients: np.ndarray,
    persistence_length: float,
) -> Chapter5WLCHarmonicLocalization:
    """Return the leading high-persistence polar localization formulas."""

    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    geometry = chapter5_wlc_pole_field_geometry(basis, field_coefficients)
    alpha = float(np.sqrt(geometry.pole_curvature * persistence))
    gap = float(np.sqrt(geometry.pole_curvature / persistence))
    return Chapter5WLCHarmonicLocalization(
        pole_geometry=geometry,
        persistence_length=persistence,
        localization_parameter=alpha,
        spectral_gap=gap,
        dominant_eigenvalue=float(-geometry.minimum_field - gap),
        dominant_overlap=float(2.0 / alpha),
        order_parameter_defect=float(3.0 / (2.0 * alpha)),
        angular_width=float(alpha**-0.5),
        modal_scale=float(alpha**0.5),
    )


def solve_chapter5_wlc_rigid_binodal_asymptote(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
) -> Chapter5WLCRigidBinodalAsymptote:
    """Solve the limiting isotropic state and singular nematic prefactors."""

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    excluded = float(excluded_volume_scale)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(excluded) or excluded <= 0.0:
        raise ValueError("excluded_volume_scale must be finite and positive")
    prefactor = float(np.exp(-beta * stacking_energy))

    def isotropic_state(density: float) -> tuple[float, float, float]:
        mean_length = 0.5 * (
            1.0 + np.sqrt(1.0 + 4.0 * density / prefactor)
        )
        ratio = 1.0 - 1.0 / mean_length
        physical_multiplier = (
            -np.log(ratio) - excluded * np.pi * density / 2.0
        )
        return physical_multiplier, ratio, mean_length

    lower = np.finfo(float).eps
    upper = 1.0
    while isotropic_state(upper)[0] > 0.0:
        upper *= 2.0
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        if isotropic_state(midpoint)[0] > 0.0:
            lower = midpoint
        else:
            upper = midpoint
    isotropic_density = 0.5 * (lower + upper)
    _, ratio, isotropic_mean = isotropic_state(isotropic_density)
    isotropic_pressure = float(
        isotropic_density / isotropic_mean
        + excluded * np.pi * isotropic_density**2 / 4.0
    )
    density_amplitude = float(
        (
            np.sqrt(2.0)
            * isotropic_pressure
            / (excluded ** (2.0 / 3.0) * np.pi ** (1.0 / 3.0))
        )
        ** (3.0 / 5.0)
    )
    localization_amplitude = float(
        (excluded * density_amplitude * np.sqrt(np.pi)) ** (2.0 / 3.0)
    )
    curvature_amplitude = float(
        (excluded * density_amplitude * np.sqrt(np.pi)) ** (4.0 / 3.0)
    )
    mean_amplitude = float(
        np.sqrt(isotropic_pressure / (np.sqrt(2.0) * prefactor))
    )
    return Chapter5WLCRigidBinodalAsymptote(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded,
        stacking_prefactor=prefactor,
        isotropic_molecular_density=float(isotropic_density),
        isotropic_geometric_ratio=float(ratio),
        isotropic_mean_length=float(isotropic_mean),
        isotropic_osmotic_pressure=isotropic_pressure,
        nematic_density_amplitude=density_amplitude,
        localization_amplitude=localization_amplitude,
        curvature_amplitude=curvature_amplitude,
        mean_length_amplitude=mean_amplitude,
        tail_gap_amplitude=float(1.0 / mean_amplitude),
        order_defect_amplitude=float(3.0 / (2.0 * localization_amplitude)),
        modal_scale_amplitude=float(np.sqrt(localization_amplitude)),
    )


def evaluate_chapter5_wlc_rigid_binodal_scaling(
    asymptote: Chapter5WLCRigidBinodalAsymptote,
    persistence_length: float,
) -> Chapter5WLCRigidBinodalScaling:
    """Evaluate the leading singular-binodal powers at finite persistence."""

    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    nematic_density = (
        asymptote.nematic_density_amplitude * persistence ** (1.0 / 5.0)
    )
    mean_length = asymptote.mean_length_amplitude * np.sqrt(persistence)
    tail_gap = asymptote.tail_gap_amplitude / np.sqrt(persistence)
    order_defect = (
        asymptote.order_defect_amplitude * persistence ** (-4.0 / 5.0)
    )
    alpha = asymptote.localization_amplitude * persistence ** (4.0 / 5.0)
    curvature = asymptote.curvature_amplitude * persistence ** (3.0 / 5.0)
    modal_scale = asymptote.modal_scale_amplitude * persistence ** (2.0 / 5.0)
    return Chapter5WLCRigidBinodalScaling(
        persistence_length=persistence,
        isotropic_molecular_density=asymptote.isotropic_molecular_density,
        nematic_molecular_density=float(nematic_density),
        nematic_mean_length=float(mean_length),
        tail_gap=float(tail_gap),
        order_parameter=float(1.0 - order_defect),
        order_parameter_defect=float(order_defect),
        localization_parameter=float(alpha),
        pole_curvature=float(curvature),
        modal_scale=float(modal_scale),
        nematic_osmotic_pressure=asymptote.isotropic_osmotic_pressure,
    )
