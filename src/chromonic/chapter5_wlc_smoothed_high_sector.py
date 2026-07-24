"""WLC-smoothed high-angular-sector response bounds for Chapter 5.

The result in this module is deliberately conditional on an independently
certified fixed-mass response estimate

    <g, S g> <= C_WLC <g, (-Delta)^(-1) g>.

It turns that Sobolev response estimate into an explicit high-sector bound.
Supplying a small numerical value without certifying the premise never closes
the production gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


@dataclass(frozen=True)
class Chapter5WLCSmoothedHighSectorCertificate:
    """Conditional ``l^-5`` bound for the interaction-weighted response."""

    retained_maximum_degree: int
    first_high_degree: int
    molecular_density: float
    angular_excluded_scale: float
    response_sobolev_bound: float
    onsager_magnitude: float
    laplacian_eigenvalue: float
    interaction_hminus1_ratio: float
    inverse_fifth_scaled_ratio: float
    smoothed_high_sector_bound: float
    contraction_threshold: float
    maximum_admissible_response_sobolev_bound: float
    onsager_recurrence_monotone: bool
    sobolev_response_certified: bool
    numerical_gate_passed: bool
    production_gate_passed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.onsager_recurrence_monotone
            and self.sobolev_response_certified
            and self.numerical_gate_passed
            and self.production_gate_passed
            and self.status == "chapter5_wlc_smoothed_high_sector_certified"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be a positive even integer")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError(f"{name} must be a positive even integer")
    return degree


def evaluate_chapter5_wlc_smoothed_high_sector(
    *,
    retained_maximum_degree: int,
    molecular_density: float,
    angular_excluded_scale: float,
    response_sobolev_bound: float,
    response_sobolev_certified: bool,
    contraction_threshold: float = 1.0,
) -> Chapter5WLCSmoothedHighSectorCertificate:
    """Apply the WLC Sobolev-response theorem above one angular cutoff.

    Let ``S`` be the positive fixed-mass response and suppose an independent
    proof supplies

    ``<g,Sg> <= C_WLC <g,(-Delta)^(-1)g>``.

    In the sector of even spherical harmonics with degree ``l > L``, the
    attractive Onsager weight is ``2 d rho (-kappa_l)``.  Positivity and
    insertion of the two Sobolev half-weights therefore give

    ``||Q_L (-W)^(1/2) S (-W)^(1/2) Q_L||
       <= C_WLC max_{l>L} 2 d rho (-kappa_l)/(l(l+1))``.

    The exact Onsager recurrence makes the maximum the first omitted even
    degree.  Since ``-kappa_l = O(l^-3)``, the complete ratio is ``O(l^-5)``.
    """

    retained = _even_degree(
        retained_maximum_degree,
        "retained_maximum_degree",
    )
    density = _positive_real(molecular_density, "molecular_density")
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    response_bound = _positive_real(
        response_sobolev_bound,
        "response_sobolev_bound",
    )
    threshold = _positive_real(
        contraction_threshold,
        "contraction_threshold",
    )
    if not isinstance(response_sobolev_certified, (bool, np.bool_)):
        raise TypeError("response_sobolev_certified must be boolean")
    response_certified = bool(response_sobolev_certified)

    first_high = retained + 2
    magnitude = float(
        -chapter6_onsager_even_eigenvalue_closed_form(first_high)
    )
    laplacian = float(first_high * (first_high + 1))
    raw_ratio = float(2.0 * excluded * density * magnitude / laplacian)
    ratio = math.nextafter(raw_ratio, math.inf)
    raw_bound = float(response_bound * ratio)
    high_bound = math.nextafter(raw_bound, math.inf)
    scaled = math.nextafter(ratio * first_high**5, math.inf)
    admissible = math.nextafter(threshold / ratio, -math.inf)

    half_degree = first_high // 2
    onsager_ratio = float(
        (4.0 * half_degree**2 - 1.0)
        / (4.0 * (half_degree + 1.0) * (half_degree + 2.0))
    )
    laplacian_ratio = float(
        first_high
        * (first_high + 1.0)
        / ((first_high + 2.0) * (first_high + 3.0))
    )
    recurrence_monotone = bool(
        magnitude > 0.0
        and 0.0 < onsager_ratio < 1.0
        and 0.0 < laplacian_ratio < 1.0
        and 0.0 < onsager_ratio * laplacian_ratio < 1.0
    )
    numerical_gate = bool(
        recurrence_monotone
        and all(
            math.isfinite(value) and value > 0.0
            for value in (
                ratio,
                scaled,
                high_bound,
                admissible,
            )
        )
        and high_bound < threshold
    )
    production_gate = bool(response_certified and numerical_gate)
    return Chapter5WLCSmoothedHighSectorCertificate(
        retained_maximum_degree=retained,
        first_high_degree=first_high,
        molecular_density=density,
        angular_excluded_scale=excluded,
        response_sobolev_bound=response_bound,
        onsager_magnitude=magnitude,
        laplacian_eigenvalue=laplacian,
        interaction_hminus1_ratio=ratio,
        inverse_fifth_scaled_ratio=scaled,
        smoothed_high_sector_bound=high_bound,
        contraction_threshold=threshold,
        maximum_admissible_response_sobolev_bound=admissible,
        onsager_recurrence_monotone=recurrence_monotone,
        sobolev_response_certified=response_certified,
        numerical_gate_passed=numerical_gate,
        production_gate_passed=production_gate,
        status=(
            "chapter5_wlc_smoothed_high_sector_certified"
            if production_gate
            else "chapter5_wlc_smoothed_high_sector_open"
        ),
    )
