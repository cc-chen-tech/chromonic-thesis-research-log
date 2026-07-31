"""Qualitative persistence continuation of the continuous coexistence root.

This module records the Banach-space implicit-function consequence of the
strict baseline source and common-tangent certificates.  It deliberately does
not invent a numerical persistence half-width: that requires a uniform
``log(l_p)`` derivative transfer and is handled by the separate branch-tube
certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_continuum_common_tangent_root import (
    Chapter5WLCContinuumCommonTangentRoot,
)
from chromonic.chapter5_wlc_source_completion import (
    Chapter5WLCSourceCompletionCertificate,
)


@dataclass(frozen=True)
class Chapter5WLCContinuumPersistenceIFT:
    """Existence of one unspecified nonzero log-persistence neighborhood."""

    baseline_persistence_length: float
    source_invariance_slack_lower: float
    source_contraction_margin_lower: float
    root_krawczyk_margin_lower: float
    tail_gap_lower: float
    wlc_semigroup_analytic_for_positive_persistence: bool
    annealed_resolvent_analytic_from_tail_gap: bool
    stationary_source_locally_analytic: bool
    reduced_common_tangent_locally_analytic: bool
    nonzero_persistence_neighborhood_exists: bool
    quantitative_half_width_certified: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.baseline_persistence_length > 0.0
            and self.source_invariance_slack_lower > 0.0
            and self.source_contraction_margin_lower > 0.0
            and self.root_krawczyk_margin_lower > 0.0
            and self.tail_gap_lower > 0.0
            and self.wlc_semigroup_analytic_for_positive_persistence
            and self.annealed_resolvent_analytic_from_tail_gap
            and self.stationary_source_locally_analytic
            and self.reduced_common_tangent_locally_analytic
            and self.nonzero_persistence_neighborhood_exists
            and not self.quantitative_half_width_certified
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_continuum_persistence_ift_neighborhood_exists"
        )


def _positive(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real")
    return result


def certify_chapter5_wlc_continuum_persistence_ift(
    *,
    baseline_persistence_length: float,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    common_tangent_root: Chapter5WLCContinuumCommonTangentRoot,
) -> Chapter5WLCContinuumPersistenceIFT:
    """Apply the analytic implicit-function theorem at the baseline root.

    For positive finite ``l_p`` the WLC generator is an analytic
    heat-semigroup family in ``s=log(l_p/l_p0)``.  A positive annealed tail gap
    makes the all-length geometric resolvent analytic.  The strict source
    contraction therefore gives a locally unique analytic stationary source.
    Substitution into the reduced free energy yields an analytic
    two-dimensional common-tangent residual.  Strict Krawczyk inclusion at
    the baseline root makes its reduced Jacobian invertible, so the analytic
    implicit-function theorem supplies one locally unique coexistence branch
    for some nonzero open interval in ``s``.

    The theorem is qualitative.  No numerical half-width is returned until a
    uniform parameter-derivative enclosure closes.
    """

    persistence = _positive(
        baseline_persistence_length,
        "baseline_persistence_length",
    )
    if not isinstance(
        source_completion,
        Chapter5WLCSourceCompletionCertificate,
    ):
        raise TypeError("source_completion must be a typed certificate")
    if not isinstance(
        common_tangent_root,
        Chapter5WLCContinuumCommonTangentRoot,
    ):
        raise TypeError("common_tangent_root must be a typed certificate")
    if not source_completion.source_enclosed or not source_completion.locally_unique:
        raise ValueError("source_completion must enclose a locally unique source")
    if not common_tangent_root.closed:
        raise ValueError("common_tangent_root must be certified")

    radii = source_completion.radii_certificate
    source_slack = math.nextafter(
        float(np.min(radii.invariance_slacks)),
        -math.inf,
    )
    contraction_margin = math.nextafter(
        1.0 - float(radii.weighted_contraction_bound),
        -math.inf,
    )
    root_margins = []
    for radius, lower, upper in zip(
        common_tangent_root.density_radii,
        common_tangent_root.krawczyk.krawczyk_lower,
        common_tangent_root.krawczyk.krawczyk_upper,
    ):
        radius_decimal = Decimal.from_float(radius)
        root_margins.append(
            float(
                min(
                    radius_decimal + lower,
                    radius_decimal - upper,
                )
            )
        )
    root_margin = math.nextafter(min(root_margins), -math.inf)
    # The aggregate-length normalizability margin is the certified spectral
    # tail gap carried by the coexistence root.  The source working radius is
    # an interaction-energy distance and must not be mixed into this scalar.
    gap = float(common_tangent_root.tail_gap_lower)
    exists = bool(
        source_slack > 0.0
        and contraction_margin > 0.0
        and root_margin > 0.0
        and gap > 0.0
    )
    return Chapter5WLCContinuumPersistenceIFT(
        baseline_persistence_length=persistence,
        source_invariance_slack_lower=source_slack,
        source_contraction_margin_lower=contraction_margin,
        root_krawczyk_margin_lower=root_margin,
        tail_gap_lower=gap,
        wlc_semigroup_analytic_for_positive_persistence=True,
        annealed_resolvent_analytic_from_tail_gap=True,
        stationary_source_locally_analytic=exists,
        reduced_common_tangent_locally_analytic=exists,
        nonzero_persistence_neighborhood_exists=exists,
        quantitative_half_width_certified=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_continuum_persistence_ift_neighborhood_exists"
            if exists
            else "chapter5_wlc_continuum_persistence_ift_open"
        ),
    )
