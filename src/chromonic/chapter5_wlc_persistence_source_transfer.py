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
from chromonic.chapter5_wlc_h4_semigroup import _arb_abs_upper
from chromonic.chapter6_wlc_arb_p2468_box import (
    Chapter6ArbP2468CorrelatedBoxCell,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
    evaluate_chapter6_arb_symmetric_quadratic_tensor_nd,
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


@dataclass(frozen=True)
class Chapter5WLCPersistenceResponseTarget:
    """Sufficient entrywise majorant variation allowed by source slack."""

    log_persistence_half_width: float
    low_radius: float
    high_radius: float
    low_slack_after_predictor: float
    high_slack_after_predictor: float
    allowable_majorant_entry_variation_lower: float
    required_majorant_derivative_upper: float
    predictor_budget_enclosed: bool
    persistence_response_derivative_enclosed: bool
    source_rectangle_transferred: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.log_persistence_half_width > 0.0
            and self.low_radius > 0.0
            and self.high_radius > 0.0
            and self.low_slack_after_predictor > 0.0
            and self.high_slack_after_predictor > 0.0
            and self.allowable_majorant_entry_variation_lower > 0.0
            and self.required_majorant_derivative_upper > 0.0
            and self.predictor_budget_enclosed
            and not self.persistence_response_derivative_enclosed
            and not self.source_rectangle_transferred
            and self.status == "chapter5_wlc_persistence_response_target_positive"
        )


@dataclass(frozen=True)
class Chapter5WLCPersistenceLowResponseTransfer:
    """Structured P2468 low-response enclosure on a persistence box."""

    baseline_center_low_response_upper: float
    uniform_low_response_upper: float
    persistence_response_variation_upper: float
    required_response_variation_upper: float
    response_dimension: int
    correlated_quadratic_cell_enclosed: bool
    structured_persistence_low_response_enclosed: bool
    high_response_transferred: bool
    source_rectangle_transferred: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            0.0 <= self.baseline_center_low_response_upper < 1.0
            and self.uniform_low_response_upper
            >= self.baseline_center_low_response_upper
            and 0.0 <= self.persistence_response_variation_upper
            < self.required_response_variation_upper
            and self.response_dimension == 4
            and self.correlated_quadratic_cell_enclosed
            and self.structured_persistence_low_response_enclosed
            and not self.high_response_transferred
            and not self.source_rectangle_transferred
            and self.status
            == "chapter5_wlc_persistence_low_response_enclosed"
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


def evaluate_chapter5_wlc_persistence_response_target(
    *,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    predictor_budget: Chapter5WLCPersistenceSourcePredictorBudget,
) -> Chapter5WLCPersistenceResponseTarget:
    """Convert remaining radii slack into a mixed-response target.

    If every entry of the nonnegative two-block majorant grows by at most
    ``epsilon``, each image component grows by at most
    ``epsilon * (R_low + R_high)``.  The returned lower bound on admissible
    ``epsilon`` is therefore sufficient for both invariance and contraction.
    It is a target only; no persistence response derivative is asserted.
    """

    if not isinstance(source_completion, Chapter5WLCSourceCompletionCertificate):
        raise TypeError("source_completion must be a typed source certificate")
    if not source_completion.source_enclosed:
        raise ValueError("source_completion must enclose the center source")
    if not isinstance(
        predictor_budget,
        Chapter5WLCPersistenceSourcePredictorBudget,
    ):
        raise TypeError("predictor_budget must be typed")
    if not predictor_budget.closed:
        raise ValueError("predictor_budget must be closed")
    radii = source_completion.radii_certificate
    low_radius = float(radii.proposed_low_radius)
    high_radius = float(radii.proposed_high_radius)
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_FLOOR
        radius_sum = (
            Decimal.from_float(low_radius)
            + Decimal.from_float(high_radius)
        )
        allowable = min(
            Decimal.from_float(
                predictor_budget.low_invariance_slack_after_predictor
            ),
            Decimal.from_float(
                predictor_budget.high_invariance_slack_after_predictor
            ),
        ) / radius_sum
        derivative_target = allowable / Decimal.from_float(
            predictor_budget.log_persistence_half_width
        )
    allowable_lower = _lower(allowable)
    derivative_lower = _lower(derivative_target)
    positive = bool(allowable_lower > 0.0 and derivative_lower > 0.0)
    return Chapter5WLCPersistenceResponseTarget(
        log_persistence_half_width=(
            predictor_budget.log_persistence_half_width
        ),
        low_radius=low_radius,
        high_radius=high_radius,
        low_slack_after_predictor=(
            predictor_budget.low_invariance_slack_after_predictor
        ),
        high_slack_after_predictor=(
            predictor_budget.high_invariance_slack_after_predictor
        ),
        allowable_majorant_entry_variation_lower=allowable_lower,
        required_majorant_derivative_upper=derivative_lower,
        predictor_budget_enclosed=True,
        persistence_response_derivative_enclosed=False,
        source_rectangle_transferred=False,
        status=(
            "chapter5_wlc_persistence_response_target_positive"
            if positive
            else "chapter5_wlc_persistence_response_target_open"
        ),
    )


def certify_chapter5_wlc_persistence_low_response_transfer(
    *,
    correlated_response_cell: Chapter6ArbP2468CorrelatedBoxCell,
    baseline_center_low_response_upper: float,
    required_response_variation_upper: float,
) -> Chapter5WLCPersistenceLowResponseTransfer:
    """Reconstruct and norm the interval P2468 response matrix.

    The quadratic rays retain the actual diagonal diffusion uncertainty.
    The maximum absolute interval row sum is a directed operator-norm upper
    bound and does not replace the still-open high-sector transfer.
    """

    if not isinstance(
        correlated_response_cell,
        Chapter6ArbP2468CorrelatedBoxCell,
    ):
        raise TypeError("correlated_response_cell must be typed")
    if (
        not correlated_response_cell.closed
        or correlated_response_cell.common_derivative_order != 2
    ):
        raise ValueError("a closed quadratic correlated response cell is required")
    baseline = float(baseline_center_low_response_upper)
    required = float(required_response_variation_upper)
    if not math.isfinite(baseline) or baseline < 0.0 or baseline >= 1.0:
        raise ValueError("baseline_center_low_response_upper must lie in [0,1)")
    if not math.isfinite(required) or required <= 0.0:
        raise ValueError("required_response_variation_upper must be positive")
    frame = chapter6_p2468_anchored_quadratic_frame()
    tensor = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
        tuple(
            path.normalized_second_derivative_ball
            for path in correlated_response_cell.directional_jets
        ),
        frame=frame,
    )
    if not tensor.closed:
        raise RuntimeError("quadratic response tensor did not enclose")
    row_sums = []
    for row in range(frame.dimension):
        entries = []
        for column in range(frame.dimension):
            multi_index = tuple(
                2 if index == row == column
                else 1 if index == row or index == column
                else 0
                for index in range(frame.dimension)
            )
            entries.append(_arb_abs_upper(tensor.component_balls[multi_index]))
        row_sums.append(math.nextafter(math.fsum(entries), math.inf))
    uniform = max(row_sums)
    variation = math.nextafter(max(0.0, uniform - baseline), math.inf)
    enclosed = bool(variation < required)
    return Chapter5WLCPersistenceLowResponseTransfer(
        baseline_center_low_response_upper=baseline,
        uniform_low_response_upper=uniform,
        persistence_response_variation_upper=variation,
        required_response_variation_upper=required,
        response_dimension=frame.dimension,
        correlated_quadratic_cell_enclosed=True,
        structured_persistence_low_response_enclosed=enclosed,
        high_response_transferred=False,
        source_rectangle_transferred=False,
        status=(
            "chapter5_wlc_persistence_low_response_enclosed"
            if enclosed
            else "chapter5_wlc_persistence_low_response_open"
        ),
    )
