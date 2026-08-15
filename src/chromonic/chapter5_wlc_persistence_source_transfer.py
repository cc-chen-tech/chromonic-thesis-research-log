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
    Chapter5WLCAffinePersistenceL2Derivative,
    Chapter5WLCAffinePersistenceSemigroupDerivative,
)
from chromonic.chapter5_wlc_source_completion import (
    Chapter5WLCSourceCompletionCertificate,
)
from chromonic.chapter5_wlc_h4_semigroup import _arb_abs_upper
from chromonic.chapter5_wlc_high_block_trace import (
    Chapter5WLCHighBlockTraceCertificate,
)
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


@dataclass(frozen=True)
class Chapter5WLCCorrelatedPersistenceLowResponseTransfer:
    """Low response transported along one shared persistence direction."""

    baseline_center_low_response_upper: float
    base_uniform_low_response_upper: float
    uniform_low_response_upper: float
    base_response_variation_upper: float
    directional_response_frobenius_upper: float
    directional_response_variation_upper: float
    persistence_response_variation_upper: float
    required_response_variation_upper: float
    log_persistence_half_width: float
    response_dimension: int
    base_response_cell_enclosed: bool
    correlated_persistence_direction_enclosed: bool
    structured_persistence_low_response_enclosed: bool
    high_response_transferred: bool
    source_rectangle_transferred: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            0.0 <= self.baseline_center_low_response_upper < 1.0
            and self.base_uniform_low_response_upper
            >= self.baseline_center_low_response_upper
            and self.uniform_low_response_upper
            >= self.base_uniform_low_response_upper
            and self.base_response_variation_upper >= 0.0
            and self.directional_response_frobenius_upper >= 0.0
            and self.directional_response_variation_upper >= 0.0
            and self.persistence_response_variation_upper
            >= self.base_response_variation_upper
            + self.directional_response_variation_upper
            and self.persistence_response_variation_upper
            < self.required_response_variation_upper
            and self.log_persistence_half_width > 0.0
            and self.response_dimension == 4
            and self.base_response_cell_enclosed
            and self.correlated_persistence_direction_enclosed
            and self.structured_persistence_low_response_enclosed
            and not self.high_response_transferred
            and not self.source_rectangle_transferred
            and self.status
            == "chapter5_wlc_correlated_persistence_low_response_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCPersistenceNonlinearTensorTransfer:
    """Uniform nonlinear source-tensor bounds on a persistence box."""

    log_persistence_half_width: float
    low_cubic_response_upper: float
    low_quartic_response_upper: float
    one_high_cubic_response_upper: float
    one_high_quartic_response_upper: float
    two_high_quartic_response_upper: float
    low_cubic_enclosed: bool
    low_quartic_enclosed: bool
    one_high_cubic_enclosed: bool
    one_high_quartic_enclosed: bool
    two_high_quartic_enclosed: bool
    persistence_nonlinear_tensors_enclosed: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.log_persistence_half_width > 0.0
            and self.low_cubic_enclosed
            and self.low_quartic_enclosed
            and self.one_high_cubic_enclosed
            and self.one_high_quartic_enclosed
            and self.two_high_quartic_enclosed
            and self.persistence_nonlinear_tensors_enclosed
            and not self.source_rectangle_transferred
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_persistence_nonlinear_tensors_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCPersistenceSourceRectangle:
    """Uniform locally unique stationary source on a persistence interval."""

    baseline_persistence_length: float
    log_persistence_half_width: float
    persistence_length_interval: tuple[float, float]
    source_completion: Chapter5WLCSourceCompletionCertificate
    predictor_residual_invariance_enclosed: bool
    structured_persistence_low_response_enclosed: bool
    high_response_transferred: bool
    persistence_nonlinear_tensors_enclosed: bool
    source_rectangle_transferred: bool
    thermodynamic_transfer_enclosed: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        lower, upper = self.persistence_length_interval
        return bool(
            self.baseline_persistence_length > 0.0
            and self.log_persistence_half_width > 0.0
            and 0.0 < lower < self.baseline_persistence_length < upper
            and self.source_completion.source_enclosed
            and self.source_completion.locally_unique
            and self.predictor_residual_invariance_enclosed
            and self.structured_persistence_low_response_enclosed
            and self.high_response_transferred
            and self.persistence_nonlinear_tensors_enclosed
            and self.source_rectangle_transferred
            and not self.thermodynamic_transfer_enclosed
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_persistence_source_rectangle_transferred"
        )


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def _lower(value: Decimal) -> float:
    return math.nextafter(float(value), -math.inf)


def certify_chapter5_wlc_persistence_source_predictor_budget(
    *,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    represented_source_predictor: Chapter5WLCArbAffineSourcePredictor,
    remote_derivative: (
        Chapter5WLCAffinePersistenceSemigroupDerivative
        | Chapter5WLCAffinePersistenceL2Derivative
    ),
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
        (
            Chapter5WLCAffinePersistenceSemigroupDerivative,
            Chapter5WLCAffinePersistenceL2Derivative,
        ),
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


def certify_chapter5_wlc_correlated_persistence_low_response_transfer(
    *,
    base_response_transfer: Chapter5WLCPersistenceLowResponseTransfer | None = None,
    baseline_center_low_response_upper: float | None = None,
    base_uniform_low_response_upper: float | None = None,
    base_response_cell_enclosed: bool | None = None,
    log_persistence_half_width: float,
    directional_response_frobenius_upper: float,
    required_response_variation_upper: float,
) -> Chapter5WLCCorrelatedPersistenceLowResponseTransfer:
    """Transport a low Hessian along one common log-persistence variable.

    If ``H(s)`` is the four-mode low response, the mean-value theorem and
    ``||M||_infinity <= sqrt(4) ||M||_F`` give

    ``||H(s)-H(0)||_infinity <= 2 h sup ||dH/ds||_F``.

    The derivative bound must therefore come from one correlated generator
    direction.  It must not be reconstructed from independent entrywise
    generator radii.
    """

    direct_base_supplied = any(
        value is not None
        for value in (
            baseline_center_low_response_upper,
            base_uniform_low_response_upper,
            base_response_cell_enclosed,
        )
    )
    if base_response_transfer is not None and direct_base_supplied:
        raise ValueError("provide exactly one source of base-response evidence")
    if base_response_transfer is not None:
        if not isinstance(
            base_response_transfer,
            Chapter5WLCPersistenceLowResponseTransfer,
        ):
            raise TypeError("base_response_transfer must be typed")
        if not base_response_transfer.closed:
            raise ValueError("base_response_transfer must be closed")
        baseline = base_response_transfer.baseline_center_low_response_upper
        base_uniform = base_response_transfer.uniform_low_response_upper
        base_variation = (
            base_response_transfer.persistence_response_variation_upper
        )
        base_enclosed = True
    else:
        if not direct_base_supplied or any(
            value is None
            for value in (
                baseline_center_low_response_upper,
                base_uniform_low_response_upper,
                base_response_cell_enclosed,
            )
        ):
            raise ValueError("complete base-response evidence is required")
        if not isinstance(base_response_cell_enclosed, bool):
            raise TypeError("base_response_cell_enclosed must be boolean")
        baseline = float(baseline_center_low_response_upper)
        base_uniform = float(base_uniform_low_response_upper)
        if (
            not math.isfinite(baseline)
            or not math.isfinite(base_uniform)
            or baseline < 0.0
            or baseline >= 1.0
            or base_uniform < baseline
        ):
            raise ValueError("base response bounds must be finite and ordered")
        base_variation = math.nextafter(
            base_uniform - baseline,
            math.inf,
        )
        base_enclosed = base_response_cell_enclosed
    half_width = float(log_persistence_half_width)
    derivative = float(directional_response_frobenius_upper)
    required = float(required_response_variation_upper)
    if not math.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("log_persistence_half_width must be positive")
    if not math.isfinite(derivative) or derivative < 0.0:
        raise ValueError(
            "directional_response_frobenius_upper must be nonnegative"
        )
    if not math.isfinite(required) or required <= 0.0:
        raise ValueError("required_response_variation_upper must be positive")

    directional_variation = math.nextafter(
        2.0 * derivative * half_width,
        math.inf,
    )
    total_variation = math.nextafter(
        base_variation + directional_variation,
        math.inf,
    )
    uniform = math.nextafter(
        baseline + total_variation,
        math.inf,
    )
    enclosed = bool(total_variation < required)
    return Chapter5WLCCorrelatedPersistenceLowResponseTransfer(
        baseline_center_low_response_upper=(
            baseline
        ),
        base_uniform_low_response_upper=base_uniform,
        uniform_low_response_upper=uniform,
        base_response_variation_upper=base_variation,
        directional_response_frobenius_upper=derivative,
        directional_response_variation_upper=directional_variation,
        persistence_response_variation_upper=total_variation,
        required_response_variation_upper=required,
        log_persistence_half_width=half_width,
        response_dimension=4,
        base_response_cell_enclosed=base_enclosed,
        correlated_persistence_direction_enclosed=True,
        structured_persistence_low_response_enclosed=bool(
            enclosed and base_enclosed
        ),
        high_response_transferred=False,
        source_rectangle_transferred=False,
        status=(
            "chapter5_wlc_correlated_persistence_low_response_enclosed"
            if enclosed and base_enclosed
            else "chapter5_wlc_correlated_persistence_low_response_open"
        ),
    )


def certify_chapter5_wlc_persistence_nonlinear_tensor_transfer(
    *,
    log_persistence_half_width: float,
    low_cubic_response_upper: float,
    low_quartic_response_upper: float,
    one_high_cubic_response_upper: float,
    one_high_quartic_response_upper: float,
    two_high_quartic_response_upper: float,
    low_cubic_enclosed: bool,
    low_quartic_enclosed: bool,
    one_high_cubic_enclosed: bool,
    one_high_quartic_enclosed: bool,
    two_high_quartic_enclosed: bool,
) -> Chapter5WLCPersistenceNonlinearTensorTransfer:
    """Combine five independently enclosed nonlinear tensor sectors.

    This gate is deliberately narrower than a source-rectangle theorem.  It
    certifies only that the tensor bounds used by the source majorant remain
    below their declared budgets on a nonzero persistence interval.
    """

    half_width = float(log_persistence_half_width)
    bounds = tuple(
        float(value)
        for value in (
            low_cubic_response_upper,
            low_quartic_response_upper,
            one_high_cubic_response_upper,
            one_high_quartic_response_upper,
            two_high_quartic_response_upper,
        )
    )
    if not math.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("log_persistence_half_width must be positive")
    if any(not math.isfinite(value) or value < 0.0 for value in bounds):
        raise ValueError("every nonlinear response bound must be nonnegative")
    evidence = tuple(
        bool(value)
        for value in (
            low_cubic_enclosed,
            low_quartic_enclosed,
            one_high_cubic_enclosed,
            one_high_quartic_enclosed,
            two_high_quartic_enclosed,
        )
    )
    enclosed = bool(all(evidence))
    return Chapter5WLCPersistenceNonlinearTensorTransfer(
        log_persistence_half_width=half_width,
        low_cubic_response_upper=bounds[0],
        low_quartic_response_upper=bounds[1],
        one_high_cubic_response_upper=bounds[2],
        one_high_quartic_response_upper=bounds[3],
        two_high_quartic_response_upper=bounds[4],
        low_cubic_enclosed=evidence[0],
        low_quartic_enclosed=evidence[1],
        one_high_cubic_enclosed=evidence[2],
        one_high_quartic_enclosed=evidence[3],
        two_high_quartic_enclosed=evidence[4],
        persistence_nonlinear_tensors_enclosed=enclosed,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_persistence_nonlinear_tensors_enclosed"
            if enclosed
            else "chapter5_wlc_persistence_nonlinear_tensors_open"
        ),
    )


def certify_chapter5_wlc_persistence_source_rectangle(
    *,
    baseline_persistence_length: float,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    predictor_budget: Chapter5WLCPersistenceSourcePredictorBudget,
    low_response_transfer: (
        Chapter5WLCPersistenceLowResponseTransfer
        | Chapter5WLCCorrelatedPersistenceLowResponseTransfer
    ),
    high_response_transfer: Chapter5WLCHighBlockTraceCertificate,
    nonlinear_tensor_transfer: Chapter5WLCPersistenceNonlinearTensorTransfer,
) -> Chapter5WLCPersistenceSourceRectangle:
    """Promote only a fully uniform stationary-source product rectangle."""

    baseline = float(baseline_persistence_length)
    if not math.isfinite(baseline) or baseline <= 0.0:
        raise ValueError("baseline_persistence_length must be positive")
    if not isinstance(source_completion, Chapter5WLCSourceCompletionCertificate):
        raise TypeError("source_completion must be typed")
    if not isinstance(
        predictor_budget,
        Chapter5WLCPersistenceSourcePredictorBudget,
    ):
        raise TypeError("predictor_budget must be typed")
    if not isinstance(
        low_response_transfer,
        (
            Chapter5WLCPersistenceLowResponseTransfer,
            Chapter5WLCCorrelatedPersistenceLowResponseTransfer,
        ),
    ):
        raise TypeError("low_response_transfer must be typed")
    if not isinstance(
        high_response_transfer,
        Chapter5WLCHighBlockTraceCertificate,
    ):
        raise TypeError("high_response_transfer must be typed")
    if not isinstance(
        nonlinear_tensor_transfer,
        Chapter5WLCPersistenceNonlinearTensorTransfer,
    ):
        raise TypeError("nonlinear_tensor_transfer must be typed")
    half_width = predictor_budget.log_persistence_half_width
    if nonlinear_tensor_transfer.log_persistence_half_width != half_width:
        raise ValueError("persistence intervals must match exactly")
    all_closed = bool(
        source_completion.source_enclosed
        and source_completion.locally_unique
        and predictor_budget.closed
        and low_response_transfer.closed
        and high_response_transfer.closed
        and nonlinear_tensor_transfer.closed
    )
    interval = (
        math.nextafter(baseline * math.exp(-half_width), -math.inf),
        math.nextafter(baseline * math.exp(half_width), math.inf),
    )
    return Chapter5WLCPersistenceSourceRectangle(
        baseline_persistence_length=baseline,
        log_persistence_half_width=half_width,
        persistence_length_interval=interval,
        source_completion=source_completion,
        predictor_residual_invariance_enclosed=(
            predictor_budget.predictor_residual_invariance_enclosed
        ),
        structured_persistence_low_response_enclosed=(
            low_response_transfer.structured_persistence_low_response_enclosed
        ),
        high_response_transferred=high_response_transfer.closed,
        persistence_nonlinear_tensors_enclosed=(
            nonlinear_tensor_transfer.persistence_nonlinear_tensors_enclosed
        ),
        source_rectangle_transferred=all_closed,
        thermodynamic_transfer_enclosed=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_persistence_source_rectangle_transferred"
            if all_closed
            else "chapter5_wlc_persistence_source_rectangle_open"
        ),
    )
