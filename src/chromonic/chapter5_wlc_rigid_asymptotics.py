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
    grid_values = field @ basis.basis_values[1:]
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
