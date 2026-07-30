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
from chromonic.chapter6_wlc_source_contraction import (
    Chapter6FixedDensitySusceptibilityBlock,
)


@dataclass(frozen=True)
class Chapter5WLCFiniteResponseSobolevDiagnostic:
    """Finite Galerkin reconstruction of the response Sobolev norm."""

    source: Chapter6FixedDensitySusceptibilityBlock
    maximum_degree: int
    degrees: np.ndarray
    laplacian_eigenvalues: np.ndarray
    interaction_weights: np.ndarray
    sobolev_congruence_scales: np.ndarray
    weighted_response_eigenvalues: tuple[np.ndarray, ...]
    maximum_weighted_response_eigenvalues: np.ndarray
    minimum_weighted_response_eigenvalue: float
    maximum_weighted_response_eigenvalue: float
    step_spread_allowance: float
    maximum_symmetry_error: float
    arithmetic_allowance: float
    finite_upper_bound: float
    finite_diagnostic_closed: bool
    continuum_response_sobolev_certified: bool
    status: str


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


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def evaluate_chapter5_wlc_finite_response_sobolev_diagnostic(
    block: Chapter6FixedDensitySusceptibilityBlock,
) -> Chapter5WLCFiniteResponseSobolevDiagnostic:
    """Reconstruct ``(-Delta)^(1/2) S (-Delta)^(1/2)`` at finite cutoff.

    The source residual has derivative ``I-W S``. The existing whitened
    response is therefore ``W^(1/2) S W^(1/2)``. A diagonal congruence by
    ``sqrt(l(l+1)/W_l)`` reconstructs the finite response Sobolev operator.
    This is a binary64 center diagnostic; it does not enclose the stationary
    source, finite-difference derivative, or continuum tail.
    """

    if not isinstance(block, Chapter6FixedDensitySusceptibilityBlock):
        raise TypeError(
            "block must be a Chapter6FixedDensitySusceptibilityBlock"
        )
    state = block.source.result.state
    degrees = np.asarray(state.basis.degrees[1:], dtype=float)
    weights = np.asarray(block.interaction_weights, dtype=float)
    if (
        degrees.shape != weights.shape
        or len(block.whitened_responses) < 2
        or np.any(~np.isfinite(degrees))
        or np.any(~np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise ValueError("finite response Sobolev inputs are inconsistent")
    laplacian = degrees * (degrees + 1.0)
    scales = np.sqrt(laplacian / weights)
    eigenvalue_rows = []
    symmetry_errors = []
    for response in block.whitened_responses:
        matrix = np.asarray(response, dtype=float)
        if matrix.shape != (len(degrees), len(degrees)):
            raise ValueError("whitened response dimension is inconsistent")
        weighted = scales[:, None] * matrix * scales[None, :]
        symmetry_errors.append(
            float(np.linalg.norm(weighted - weighted.T, ord=2))
        )
        symmetric = 0.5 * (weighted + weighted.T)
        eigenvalue_rows.append(np.linalg.eigvalsh(symmetric))
    maxima = np.asarray(
        [float(values[-1]) for values in eigenvalue_rows],
        dtype=float,
    )
    minimum = float(min(float(values[0]) for values in eigenvalue_rows))
    maximum = float(np.max(maxima))
    spread = float(np.max(maxima) - np.min(maxima))
    maximum_symmetry = float(np.max(symmetry_errors))
    arithmetic = float(
        4096.0
        * np.finfo(float).eps
        * max(
            1.0,
            abs(minimum),
            maximum,
            spread,
            maximum_symmetry,
        )
    )
    upper = float(maximum + spread + maximum_symmetry + arithmetic)
    diagnostics = (
        minimum,
        maximum,
        spread,
        maximum_symmetry,
        arithmetic,
        upper,
        *maxima,
    )
    closed = bool(
        block.finite_block_closed
        and all(math.isfinite(value) for value in diagnostics)
        and minimum > -1e-5
        and maximum > 0.0
        and spread < 1e-2
        and maximum_symmetry < 1e-2
    )
    return Chapter5WLCFiniteResponseSobolevDiagnostic(
        source=block,
        maximum_degree=int(state.basis.maximum_degree),
        degrees=_readonly(degrees),
        laplacian_eigenvalues=_readonly(laplacian),
        interaction_weights=_readonly(weights),
        sobolev_congruence_scales=_readonly(scales),
        weighted_response_eigenvalues=tuple(
            _readonly(values) for values in eigenvalue_rows
        ),
        maximum_weighted_response_eigenvalues=_readonly(maxima),
        minimum_weighted_response_eigenvalue=minimum,
        maximum_weighted_response_eigenvalue=maximum,
        step_spread_allowance=spread,
        maximum_symmetry_error=maximum_symmetry,
        arithmetic_allowance=arithmetic,
        finite_upper_bound=upper,
        finite_diagnostic_closed=closed,
        continuum_response_sobolev_certified=False,
        status=(
            "chapter5_wlc_finite_response_sobolev_diagnostic_closed"
            if closed
            else "chapter5_wlc_finite_response_sobolev_diagnostic_open"
        ),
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

    Eliminating the scalar activity at fixed mass subtracts the positive
    rank-one form ``b b*/c`` from the grand response, so it cannot increase
    the premise constant. In the sector of even spherical harmonics with
    degree ``l > L``, the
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
