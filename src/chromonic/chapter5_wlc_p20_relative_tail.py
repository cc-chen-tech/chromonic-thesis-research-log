"""P20-relative angular-tail diagnostics for Chapter 5 coexistence.

The finite coexistence root already solves every even source equation through
P20.  A useful continuum comparison must therefore start at P22 rather than
charging the complete P10+ source ball again.  This module records the
explicit residual through a represented finite degree and deliberately keeps
the remote infinite tail open.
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
class Chapter5WLCP20RelativeTailDiagnostic:
    """Explicit retained/tail split without remote-tail promotion."""

    retained_maximum_degree: int
    represented_maximum_degree: int
    first_explicit_tail_degree: int
    last_explicit_tail_degree: int
    relative_mass_residual: float
    retained_residual_l2_norm: float
    retained_residual_maximum: float
    explicit_tail_l2_norm: float
    explicit_tail_maximum: float
    explicit_tail_maximum_degree: int
    leading_tail_residuals: tuple[float, ...]
    leading_decay_ratios: tuple[float, ...]
    field_residuals: np.ndarray
    explicit_p22_to_represented_evaluated: bool
    remote_tail_enclosed: bool
    p20_relative_source_enclosed: bool
    multiplier_derivative_enclosed: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCP20H2TailTarget:
    """Sufficient H2 target for the remote interaction-energy residual.

    This is a conditional target, not a remote-tail enclosure.  For normalized
    segment coefficients ``q_l`` and ``Lambda_l=l(l+1)``,

    ``sum_(l>L) 2 d rho (-kappa_l) q_l^2``

    is at most

    ``[2 d rho (-kappa_(L+2))/Lambda_(L+2)^2] ||q||_H2^2``

    because the exact even Onsager recurrence makes
    ``(-kappa_l)/Lambda_l^2`` strictly decreasing.  The returned ceiling is
    therefore the total H2 seminorm that would suffice for the requested
    remote energy-residual budget.  Explicit represented modes only consume
    part of that ceiling; no statement about the unrepresented H2 tail is
    inferred from the remaining slack.
    """

    represented_maximum_degree: int
    next_even_degree: int
    molecular_density: float
    angular_excluded_scale: float
    required_energy_residual_upper: float
    first_omitted_onsager_magnitude_upper: float
    interaction_h2_ratio_upper: float
    explicit_h2_seminorm_upper: float
    total_h2_norm_ceiling_lower: float
    unspent_h2_squared_budget_lower: float
    h2_weight_recurrence_monotone: bool
    conditional_h2_route_feasible: bool
    remote_h2_tail_enclosed: bool
    remote_energy_tail_enclosed: bool
    status: str


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even positive integer")
    degree = int(value)
    if degree <= 0 or degree % 2:
        raise ValueError(f"{name} must be an even positive integer")
    return degree


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


def _positive(value: object, name: str) -> float:
    scalar = _finite(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def evaluate_chapter5_wlc_p20_h2_tail_target(
    *,
    represented_maximum_degree: int,
    normalized_segment_modes: object,
    molecular_density: float,
    angular_excluded_scale: float,
    required_energy_residual_upper: float,
) -> Chapter5WLCP20H2TailTarget:
    """Return the exact first-omitted H2 target, without tail promotion."""

    represented = _even_degree(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    density = _positive(molecular_density, "molecular_density")
    excluded = _positive(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    required = _positive(
        required_energy_residual_upper,
        "required_energy_residual_upper",
    )
    modes = np.asarray(normalized_segment_modes, dtype=float)
    expected = represented // 2 + 1
    if modes.shape != (expected,) or np.any(~np.isfinite(modes)):
        raise ValueError(
            "normalized_segment_modes must include every even represented mode"
        )

    degrees = np.arange(0, represented + 1, 2, dtype=float)
    laplacian = degrees * (degrees + 1.0)
    terms = laplacian**2 * modes**2
    explicit_nearest = float(math.sqrt(float(np.sum(terms))))
    arithmetic = (
        512.0
        * np.finfo(float).eps
        * max(1, len(terms))
        * max(1.0, explicit_nearest)
    )
    explicit_upper = math.nextafter(
        explicit_nearest + arithmetic,
        math.inf,
    )

    next_degree = represented + 2
    next_laplacian = float(next_degree * (next_degree + 1))
    magnitude = math.nextafter(
        -chapter6_onsager_even_eigenvalue_closed_form(next_degree),
        math.inf,
    )
    ratio = math.nextafter(
        2.0
        * excluded
        * density
        * magnitude
        / next_laplacian**2,
        math.inf,
    )
    ceiling = math.nextafter(required / math.sqrt(ratio), -math.inf)
    unspent = math.nextafter(
        ceiling**2 - explicit_upper**2,
        -math.inf,
    )
    unspent_lower = max(0.0, unspent)

    half_degree = next_degree // 2
    onsager_recurrence = (
        (4.0 * half_degree**2 - 1.0)
        / (4.0 * (half_degree + 1.0) * (half_degree + 2.0))
    )
    laplacian_recurrence = (
        next_degree
        * (next_degree + 1.0)
        / ((next_degree + 2.0) * (next_degree + 3.0))
    ) ** 2
    monotone = bool(
        0.0 < onsager_recurrence < 1.0
        and 0.0 < laplacian_recurrence < 1.0
        and 0.0 < onsager_recurrence * laplacian_recurrence < 1.0
    )
    feasible = bool(monotone and unspent > 0.0)
    return Chapter5WLCP20H2TailTarget(
        represented_maximum_degree=represented,
        next_even_degree=next_degree,
        molecular_density=density,
        angular_excluded_scale=excluded,
        required_energy_residual_upper=required,
        first_omitted_onsager_magnitude_upper=magnitude,
        interaction_h2_ratio_upper=ratio,
        explicit_h2_seminorm_upper=explicit_upper,
        total_h2_norm_ceiling_lower=ceiling,
        unspent_h2_squared_budget_lower=unspent_lower,
        h2_weight_recurrence_monotone=monotone,
        conditional_h2_route_feasible=feasible,
        remote_h2_tail_enclosed=False,
        remote_energy_tail_enclosed=False,
        status="chapter5_wlc_p20_h2_tail_target_open",
    )


def evaluate_chapter5_wlc_p20_relative_tail_diagnostic(
    *,
    retained_maximum_degree: int,
    represented_maximum_degree: int,
    field_residuals: object,
    relative_mass_residual: float,
    ratio_resolution_floor: float = 1e-15,
) -> Chapter5WLCP20RelativeTailDiagnostic:
    """Split a represented residual into retained and genuinely omitted modes.

    The leading decay ratios are diagnostics only.  Even perfect geometric
    decay through the represented cutoff cannot establish the remote tail
    without a separate analytic or interval monotonicity theorem.
    """

    retained_degree = _even_degree(
        retained_maximum_degree,
        "retained_maximum_degree",
    )
    represented_degree = _even_degree(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    if represented_degree <= retained_degree:
        raise ValueError(
            "represented_maximum_degree must exceed the retained cutoff"
        )
    residual = np.asarray(field_residuals, dtype=float)
    expected = represented_degree // 2
    if residual.shape != (expected,) or np.any(~np.isfinite(residual)):
        raise ValueError(
            "field_residuals must match the represented angular basis"
        )
    mass = _finite(relative_mass_residual, "relative_mass_residual")
    floor = _finite(ratio_resolution_floor, "ratio_resolution_floor")
    if floor <= 0.0:
        raise ValueError("ratio_resolution_floor must be positive")

    retained_count = retained_degree // 2
    retained = residual[:retained_count]
    explicit = residual[retained_count:]
    absolute_explicit = np.abs(explicit)
    maximum_index = int(np.argmax(absolute_explicit))
    maximum_degree = retained_degree + 2 * (maximum_index + 1)
    leading_values = tuple(float(value) for value in explicit[:8])
    ratios = []
    for left, right in zip(absolute_explicit[:-1], absolute_explicit[1:]):
        if left <= floor:
            break
        ratios.append(float(right / left))
        if len(ratios) == 8:
            break
    return Chapter5WLCP20RelativeTailDiagnostic(
        retained_maximum_degree=retained_degree,
        represented_maximum_degree=represented_degree,
        first_explicit_tail_degree=retained_degree + 2,
        last_explicit_tail_degree=represented_degree,
        relative_mass_residual=mass,
        retained_residual_l2_norm=float(np.linalg.norm(retained)),
        retained_residual_maximum=float(
            np.max(np.abs(retained), initial=0.0)
        ),
        explicit_tail_l2_norm=float(np.linalg.norm(explicit)),
        explicit_tail_maximum=float(
            np.max(absolute_explicit, initial=0.0)
        ),
        explicit_tail_maximum_degree=maximum_degree,
        leading_tail_residuals=leading_values,
        leading_decay_ratios=tuple(ratios),
        field_residuals=_readonly(residual),
        explicit_p22_to_represented_evaluated=True,
        remote_tail_enclosed=False,
        p20_relative_source_enclosed=False,
        multiplier_derivative_enclosed=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_p20_relative_tail_diagnostic_only",
    )
