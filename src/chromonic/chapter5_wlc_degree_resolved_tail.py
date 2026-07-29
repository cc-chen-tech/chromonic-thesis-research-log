"""Degree-resolved evidence for the Chapter 5 full-sphere response tail.

This module contains pure evidence assembly only.  It does not evaluate the
WLC response, transfer a finite-center response to the certified stationary
source rectangle, or bound the remote infinite angular tail.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Sequence


@dataclass(frozen=True)
class Chapter5WLCSignedOrderResponse:
    """One enclosed diagonal response in a fixed ``(l,m)`` direction."""

    signed_order: int
    diagonal_response_lower: float
    diagonal_response_upper: float
    interval_radius: float
    response_ball_closed: bool
    source_signature: str
    evaluator_signature: str


@dataclass(frozen=True)
class Chapter5WLCDegreeShellResponse:
    """Directed trace evidence for one complete real-harmonic shell."""

    shell_degree: int
    requested_maximum_degree: int
    represented_maximum_degree: int
    polar_quadrature_order: int
    azimuthal_quadrature_order: int
    minimum_polar_quadrature_order: int
    minimum_azimuthal_quadrature_order: int
    precision_bits: int
    signed_orders: tuple[int, ...]
    signed_order_responses: tuple[Chapter5WLCSignedOrderResponse, ...]
    source_signature: str
    evaluator_signature: str
    center_trace_upper: float
    source_transfer_upper: float
    rectangle_trace_upper: float
    maximum_interval_radius: float
    source_transfer_evidence_signature: str | None
    quadrature_sufficient: bool
    finite_center_enclosed: bool
    source_rectangle_transferred: bool
    status: str

    @property
    def rectangle_enclosed(self) -> bool:
        return bool(self.closed and self.source_rectangle_transferred)

    @property
    def closed(self) -> bool:
        expected_orders = tuple(
            range(-self.shell_degree, self.shell_degree + 1)
        )
        expected_status = (
            "chapter5_wlc_degree_shell_source_rectangle_enclosed"
            if self.source_rectangle_transferred
            else "chapter5_wlc_degree_shell_center_enclosed"
        )
        return bool(
            self.shell_degree > 0
            and self.shell_degree % 2 == 0
            and self.requested_maximum_degree
            == self.represented_maximum_degree
            and self.represented_maximum_degree >= self.shell_degree
            and self.polar_quadrature_order
            >= self.minimum_polar_quadrature_order
            and self.azimuthal_quadrature_order
            >= self.minimum_azimuthal_quadrature_order
            and self.precision_bits >= 64
            and self.signed_orders == expected_orders
            and len(self.signed_order_responses) == len(expected_orders)
            and self.quadrature_sufficient
            and self.finite_center_enclosed
            and math.isfinite(self.center_trace_upper)
            and self.center_trace_upper >= 0.0
            and math.isfinite(self.source_transfer_upper)
            and self.source_transfer_upper >= 0.0
            and math.isfinite(self.rectangle_trace_upper)
            and self.rectangle_trace_upper >= self.center_trace_upper
            and math.isfinite(self.maximum_interval_radius)
            and self.maximum_interval_radius >= 0.0
            and self.status == expected_status
        )


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _sha256(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def chapter5_wlc_degree_shell_quadrature_requirements(
    represented_maximum_degree: int,
) -> tuple[int, int]:
    """Return the conservative production quadrature schedule.

    This schedule binds the currently audited finite evaluator.  It prevents
    extrapolating the L12 grid to a larger basis.  A later exact product-degree
    proof may replace it by an equal or stronger derived condition.
    """

    represented = _positive_integer(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    if represented % 2:
        raise ValueError("represented_maximum_degree must be even")
    return 2 * represented + 8, 6 * represented + 24


def _validate_signed_order_response(
    response: Chapter5WLCSignedOrderResponse,
) -> None:
    if not isinstance(response, Chapter5WLCSignedOrderResponse):
        raise TypeError(
            "signed_order_responses must contain signed-order response objects"
        )
    if isinstance(response.signed_order, bool) or not isinstance(
        response.signed_order,
        Integral,
    ):
        raise TypeError("signed order must be an integer")
    lower = float(response.diagonal_response_lower)
    upper = float(response.diagonal_response_upper)
    if (
        not math.isfinite(lower)
        or not math.isfinite(upper)
        or lower < 0.0
        or upper < lower
    ):
        raise ValueError(
            "signed-order diagonal response bounds must be finite and ordered"
        )
    radius = float(response.interval_radius)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(
            "signed-order interval radius must be finite and nonnegative"
        )
    if not isinstance(response.response_ball_closed, bool):
        raise TypeError("response_ball_closed must be a boolean")
    if not response.response_ball_closed:
        raise ValueError("each signed order must carry a closed response ball")
    _sha256(response.source_signature, "source signature")
    _sha256(response.evaluator_signature, "evaluator signature")


def assemble_chapter5_wlc_degree_shell_response(
    *,
    shell_degree: int,
    requested_maximum_degree: int,
    represented_maximum_degree: int,
    polar_quadrature_order: int,
    azimuthal_quadrature_order: int,
    precision_bits: int,
    signed_order_responses: Sequence[Chapter5WLCSignedOrderResponse],
    source_transfer_upper: float = 0.0,
    source_rectangle_transferred: bool = False,
    source_transfer_evidence_signature: str | None = None,
) -> Chapter5WLCDegreeShellResponse:
    """Assemble one shell trace from its signed-order response balls."""

    degree = _positive_integer(shell_degree, "shell_degree")
    if degree % 2:
        raise ValueError("shell_degree must be a positive even integer")
    requested = _positive_integer(
        requested_maximum_degree,
        "requested_maximum_degree",
    )
    represented = _positive_integer(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    if requested % 2 or represented % 2:
        raise ValueError(
            "requested and represented maximum degrees must be even"
        )
    if represented != requested:
        raise ValueError(
            "represented maximum degree must equal the requested maximum degree"
        )
    if represented < degree:
        raise ValueError(
            "represented maximum degree must include the requested shell"
        )
    polar = _positive_integer(
        polar_quadrature_order,
        "polar_quadrature_order",
    )
    azimuthal = _positive_integer(
        azimuthal_quadrature_order,
        "azimuthal_quadrature_order",
    )
    minimum_polar, minimum_azimuthal = (
        chapter5_wlc_degree_shell_quadrature_requirements(represented)
    )
    quadrature_sufficient = bool(
        polar >= minimum_polar and azimuthal >= minimum_azimuthal
    )
    if not quadrature_sufficient:
        raise ValueError(
            "quadrature schedule is insufficient for the represented degree"
        )
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    if not isinstance(source_rectangle_transferred, bool):
        raise TypeError("source_rectangle_transferred must be a boolean")
    transfer = _nonnegative_real(
        source_transfer_upper,
        "source_transfer_upper",
    )
    if source_rectangle_transferred:
        if source_transfer_evidence_signature is None:
            raise ValueError(
                "source transfer evidence signature is required for transfer"
            )
        transfer_signature = _sha256(
            source_transfer_evidence_signature,
            "source transfer evidence signature",
        )
    else:
        if source_transfer_evidence_signature is not None or transfer != 0.0:
            raise ValueError(
                "source transfer evidence requires the transfer flag"
            )
        transfer_signature = None

    try:
        responses = tuple(signed_order_responses)
    except TypeError as error:
        raise TypeError(
            "signed_order_responses must be a finite sequence"
        ) from error
    expected_orders = tuple(range(-degree, degree + 1))
    actual_orders = tuple(
        int(response.signed_order)
        if isinstance(response, Chapter5WLCSignedOrderResponse)
        else 0
        for response in responses
    )
    if actual_orders != expected_orders:
        raise ValueError(
            "signed_order_responses must contain each signed order exactly once"
        )
    for response in responses:
        _validate_signed_order_response(response)
    source_signatures = {
        response.source_signature for response in responses
    }
    if len(source_signatures) != 1:
        raise ValueError(
            "every signed-order response must have one source signature"
        )
    evaluator_signatures = {
        response.evaluator_signature for response in responses
    }
    if len(evaluator_signatures) != 1:
        raise ValueError(
            "every signed-order response must have one evaluator signature"
        )

    center_trace = math.nextafter(
        math.fsum(
            float(response.diagonal_response_upper)
            for response in responses
        ),
        math.inf,
    )
    rectangle_trace = (
        math.nextafter(center_trace + transfer, math.inf)
        if source_rectangle_transferred
        else center_trace
    )
    maximum_radius = max(
        float(response.interval_radius) for response in responses
    )
    status = (
        "chapter5_wlc_degree_shell_source_rectangle_enclosed"
        if source_rectangle_transferred
        else "chapter5_wlc_degree_shell_center_enclosed"
    )
    return Chapter5WLCDegreeShellResponse(
        shell_degree=degree,
        requested_maximum_degree=requested,
        represented_maximum_degree=represented,
        polar_quadrature_order=polar,
        azimuthal_quadrature_order=azimuthal,
        minimum_polar_quadrature_order=minimum_polar,
        minimum_azimuthal_quadrature_order=minimum_azimuthal,
        precision_bits=precision,
        signed_orders=expected_orders,
        signed_order_responses=responses,
        source_signature=next(iter(source_signatures)),
        evaluator_signature=next(iter(evaluator_signatures)),
        center_trace_upper=center_trace,
        source_transfer_upper=transfer,
        rectangle_trace_upper=rectangle_trace,
        maximum_interval_radius=maximum_radius,
        source_transfer_evidence_signature=transfer_signature,
        quadrature_sufficient=quadrature_sufficient,
        finite_center_enclosed=True,
        source_rectangle_transferred=source_rectangle_transferred,
        status=status,
    )
