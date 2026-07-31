"""Residual budget for moving the continuum source in persistence length.

This module deliberately stops one gate before a source-rectangle theorem.
It combines the represented affine residual with the uniform remote angular
tail and charges both against the already certified center radii slack.  A
separate mixed response bound is still required to make the contraction
uniform over the persistence/source product rectangle.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math

from chromonic.chapter5_wlc_arb_affine_thermodynamic_predictor import (
    Chapter5WLCArbAffineSourcePredictor,
)
from chromonic.chapter5_wlc_persistence_semigroup_derivative import (
    Chapter5WLCAffinePersistenceSemigroupDerivative,
)
from chromonic.chapter5_wlc_source_completion import (
    Chapter5WLCSourceCompletionCertificate,
)


@dataclass(frozen=True)
class Chapter5WLCPersistenceSourcePredictorBudget:
    """Predictor residual charge against a center source certificate."""

    represented_maximum_degree: int
    log_persistence_half_width: float
    low_predictor_charge_upper: float
    represented_high_predictor_charge_upper: float
    remote_high_predictor_charge_upper: float
    total_high_predictor_charge_upper: float
    low_invariance_slack_before_predictor: float
    high_invariance_slack_before_predictor: float
    low_invariance_slack_after_predictor: float
    high_invariance_slack_after_predictor: float
    represented_affine_source_enclosed: bool
    remote_affine_derivative_transferred: bool
    predictor_residual_invariance_enclosed: bool
    persistence_response_uniform: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.represented_maximum_degree >= 20
            and self.represented_maximum_degree % 2 == 0
            and self.log_persistence_half_width > 0.0
            and self.low_predictor_charge_upper >= 0.0
            and self.represented_high_predictor_charge_upper >= 0.0
            and self.remote_high_predictor_charge_upper > 0.0
            and self.total_high_predictor_charge_upper
            >= self.represented_high_predictor_charge_upper
            and self.low_invariance_slack_after_predictor > 0.0
            and self.high_invariance_slack_after_predictor > 0.0
            and self.represented_affine_source_enclosed
            and self.remote_affine_derivative_transferred
            and self.predictor_residual_invariance_enclosed
            and not self.persistence_response_uniform
            and not self.source_rectangle_transferred
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_persistence_source_predictor_budget_enclosed"
        )


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def _lower(value: Decimal) -> float:
    return math.nextafter(float(value), -math.inf)


def certify_chapter5_wlc_persistence_source_predictor_budget(
    *,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    represented_source_predictor: Chapter5WLCArbAffineSourcePredictor,
    remote_derivative: Chapter5WLCAffinePersistenceSemigroupDerivative,
) -> Chapter5WLCPersistenceSourcePredictorBudget:
    """Charge the affine residual motion against the center invariance slack.

    The low residual is multiplied by the certified low-block inverse because
    the source radii theorem is written in preconditioned coordinates.  The
    high preconditioner is the identity.  No Jacobian/response variation in
    persistence is inferred from this residual calculation.
    """

    if not isinstance(source_completion, Chapter5WLCSourceCompletionCertificate):
        raise TypeError("source_completion must be a typed source certificate")
    if not source_completion.source_enclosed:
        raise ValueError("source_completion must enclose the center source")
    if not isinstance(
        represented_source_predictor,
        Chapter5WLCArbAffineSourcePredictor,
    ):
        raise TypeError("represented_source_predictor must be typed")
    if not represented_source_predictor.closed:
        raise ValueError("represented_source_predictor must be closed")
    if not isinstance(
        remote_derivative,
        Chapter5WLCAffinePersistenceSemigroupDerivative,
    ):
        raise TypeError("remote_derivative must be typed")
    if not remote_derivative.closed:
        raise ValueError("remote_derivative must be closed")
    represented = represented_source_predictor.maximum_degree
    if remote_derivative.represented_maximum_degree != represented:
        raise ValueError("represented angular cutoffs must match")
    half_width = represented_source_predictor.log_persistence_half_width
    if remote_derivative.log_persistence_half_width != half_width:
        raise ValueError("log-persistence intervals must match exactly")

    radii = source_completion.radii_certificate
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        low_charge = (
            Decimal.from_float(radii.low_inverse_norm_bound)
            * Decimal.from_float(
                represented_source_predictor.low_source_predictor_charge_upper
            )
        )
        represented_high_charge = Decimal.from_float(
            represented_source_predictor.complete_high_source_predictor_charge_upper
        )
        remote_high_charge = (
            Decimal.from_float(
                remote_derivative.uniform_remote_energy_derivative_upper
            )
            * Decimal.from_float(half_width)
        )
        total_high_charge = represented_high_charge + remote_high_charge

        context.rounding = ROUND_FLOOR
        low_after = (
            Decimal.from_float(float(radii.invariance_slacks[0]))
            - low_charge
        )
        high_after = (
            Decimal.from_float(float(radii.invariance_slacks[1]))
            - total_high_charge
        )

    low_after_float = _lower(low_after)
    high_after_float = _lower(high_after)
    enclosed = bool(low_after_float > 0.0 and high_after_float > 0.0)
    return Chapter5WLCPersistenceSourcePredictorBudget(
        represented_maximum_degree=represented,
        log_persistence_half_width=half_width,
        low_predictor_charge_upper=_upper(low_charge),
        represented_high_predictor_charge_upper=_upper(
            represented_high_charge
        ),
        remote_high_predictor_charge_upper=_upper(remote_high_charge),
        total_high_predictor_charge_upper=_upper(total_high_charge),
        low_invariance_slack_before_predictor=float(
            radii.invariance_slacks[0]
        ),
        high_invariance_slack_before_predictor=float(
            radii.invariance_slacks[1]
        ),
        low_invariance_slack_after_predictor=low_after_float,
        high_invariance_slack_after_predictor=high_after_float,
        represented_affine_source_enclosed=True,
        remote_affine_derivative_transferred=True,
        predictor_residual_invariance_enclosed=enclosed,
        persistence_response_uniform=False,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_persistence_source_predictor_budget_enclosed"
            if enclosed
            else "chapter5_wlc_persistence_source_predictor_budget_open"
        ),
    )
