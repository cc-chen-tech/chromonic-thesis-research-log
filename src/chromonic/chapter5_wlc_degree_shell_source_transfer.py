"""Rigorous source-rectangle transfer for degree-resolved response shells."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from typing import Sequence

import numpy as np

from chromonic.chapter5_wlc_degree_resolved_tail import (
    Chapter5WLCDegreeShellResponse,
    Chapter5WLCSignedOrderResponse,
    assemble_chapter5_wlc_degree_shell_response,
)


def _looks_like_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _outward_sum(values: Sequence[float]) -> float:
    return math.nextafter(math.fsum(float(value) for value in values), math.inf)


def _derived_transfer_upper(
    center_trace_upper: float,
    rectangle_trace_upper: float,
) -> float:
    difference = max(0.0, rectangle_trace_upper - center_trace_upper)
    return math.nextafter(difference, math.inf)


def _evidence_signature_payload(
    *,
    center_shell: Chapter5WLCDegreeShellResponse,
    rectangle_responses: tuple[Chapter5WLCSignedOrderResponse, ...],
    low_energy_radius: float,
    high_energy_radius: float,
    generator_tube_signature: str,
) -> dict[str, object]:
    return {
        "shell_degree": center_shell.shell_degree,
        "center_source_signature": center_shell.source_signature,
        "center_evaluator_signature": center_shell.evaluator_signature,
        "rectangle_evaluator_signature": (
            rectangle_responses[0].evaluator_signature
        ),
        "low_energy_radius": low_energy_radius.hex(),
        "high_energy_radius": high_energy_radius.hex(),
        "generator_tube_signature": generator_tube_signature,
        "rectangle_responses": [
            {
                "signed_order": response.signed_order,
                "lower": response.diagonal_response_lower.hex(),
                "upper": response.diagonal_response_upper.hex(),
                "radius": response.interval_radius.hex(),
            }
            for response in rectangle_responses
        ],
    }


def _evidence_signature(
    *,
    center_shell: Chapter5WLCDegreeShellResponse,
    rectangle_responses: tuple[Chapter5WLCSignedOrderResponse, ...],
    low_energy_radius: float,
    high_energy_radius: float,
    generator_tube_signature: str,
) -> str:
    payload = _evidence_signature_payload(
        center_shell=center_shell,
        rectangle_responses=rectangle_responses,
        low_energy_radius=low_energy_radius,
        high_energy_radius=high_energy_radius,
        generator_tube_signature=generator_tube_signature,
    )
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()


@dataclass(frozen=True)
class Chapter5WLCDegreeShellSourceTransfer:
    """One shell enclosed over the certified stationary-source rectangle."""

    center_shell: Chapter5WLCDegreeShellResponse
    rectangle_signed_order_responses: tuple[
        Chapter5WLCSignedOrderResponse,
        ...,
    ]
    signed_orders: tuple[int, ...]
    source_signature: str
    center_evaluator_signature: str
    rectangle_evaluator_signature: str
    low_energy_radius: float
    high_energy_radius: float
    center_trace_upper: float
    rectangle_trace_upper: float
    source_transfer_upper: float
    generator_tube_signature: str
    evidence_signature: str
    source_rectangle_certified: bool
    exact_gaunt_transferred: bool
    exact_source_generator_tube_transferred: bool
    every_rectangle_response_ball_closed: bool
    source_rectangle_transferred: bool
    status: str

    @property
    def closed(self) -> bool:
        expected_orders = tuple(
            range(
                -self.center_shell.shell_degree,
                self.center_shell.shell_degree + 1,
            )
        )
        center_by_order = {
            response.signed_order: response
            for response in self.center_shell.signed_order_responses
        }
        response_inventory_closed = bool(
            tuple(
                response.signed_order
                for response in self.rectangle_signed_order_responses
            )
            == expected_orders
            and len(self.rectangle_signed_order_responses)
            == len(expected_orders)
            and all(
                response.response_ball_closed
                and math.isfinite(response.diagonal_response_lower)
                and math.isfinite(response.diagonal_response_upper)
                and 0.0 <= response.diagonal_response_lower
                <= response.diagonal_response_upper
                and math.isfinite(response.interval_radius)
                and response.interval_radius >= 0.0
                and response.source_signature == self.source_signature
                and response.evaluator_signature
                == self.rectangle_evaluator_signature
                and response.diagonal_response_lower
                <= center_by_order[response.signed_order].diagonal_response_lower
                and response.diagonal_response_upper
                >= center_by_order[response.signed_order].diagonal_response_upper
                for response in self.rectangle_signed_order_responses
            )
        )
        expected_rectangle_trace = _outward_sum(
            tuple(
                response.diagonal_response_upper
                for response in self.rectangle_signed_order_responses
            )
        )
        expected_transfer = _derived_transfer_upper(
            self.center_shell.center_trace_upper,
            expected_rectangle_trace,
        )
        expected_signature = _evidence_signature(
            center_shell=self.center_shell,
            rectangle_responses=self.rectangle_signed_order_responses,
            low_energy_radius=self.low_energy_radius,
            high_energy_radius=self.high_energy_radius,
            generator_tube_signature=self.generator_tube_signature,
        )
        return bool(
            self.center_shell.closed
            and not self.center_shell.source_rectangle_transferred
            and self.signed_orders == expected_orders
            and response_inventory_closed
            and _looks_like_sha256(self.source_signature)
            and self.source_signature == self.center_shell.source_signature
            and _looks_like_sha256(self.center_evaluator_signature)
            and self.center_evaluator_signature
            == self.center_shell.evaluator_signature
            and _looks_like_sha256(self.rectangle_evaluator_signature)
            and self.low_energy_radius > 0.0
            and math.isfinite(self.low_energy_radius)
            and self.high_energy_radius > 0.0
            and math.isfinite(self.high_energy_radius)
            and self.center_trace_upper
            == self.center_shell.center_trace_upper
            and self.rectangle_trace_upper == expected_rectangle_trace
            and self.source_transfer_upper == expected_transfer
            and _looks_like_sha256(self.generator_tube_signature)
            and self.evidence_signature == expected_signature
            and self.source_rectangle_certified
            and self.exact_gaunt_transferred
            and self.exact_source_generator_tube_transferred
            and self.every_rectangle_response_ball_closed
            and self.source_rectangle_transferred
            and self.status
            == "chapter5_wlc_degree_shell_source_rectangle_transferred"
        )


def certify_chapter5_wlc_degree_shell_source_transfer(
    *,
    center_shell: Chapter5WLCDegreeShellResponse,
    rectangle_signed_order_responses: Sequence[
        Chapter5WLCSignedOrderResponse
    ],
    low_energy_radius: float,
    high_energy_radius: float,
    source_rectangle_certified: bool,
    exact_gaunt_transferred: bool,
    exact_source_generator_tube_transferred: bool,
    generator_tube_signature: str,
) -> Chapter5WLCDegreeShellSourceTransfer:
    """Bind interval response balls to the certified source rectangle."""

    if not isinstance(center_shell, Chapter5WLCDegreeShellResponse):
        raise TypeError("center_shell must be a degree-shell response")
    if not center_shell.closed or center_shell.source_rectangle_transferred:
        raise ValueError("center_shell must be a closed center-only shell")
    low_radius = _positive_real(low_energy_radius, "low_energy_radius")
    high_radius = _positive_real(high_energy_radius, "high_energy_radius")
    if not isinstance(source_rectangle_certified, bool):
        raise TypeError("source_rectangle_certified must be boolean")
    if not source_rectangle_certified:
        raise ValueError("source rectangle must be certified")
    if not isinstance(exact_gaunt_transferred, bool):
        raise TypeError("exact_gaunt_transferred must be boolean")
    if not exact_gaunt_transferred:
        raise ValueError("exact Gaunt transfer must be certified")
    if not isinstance(exact_source_generator_tube_transferred, bool):
        raise TypeError(
            "exact_source_generator_tube_transferred must be boolean"
        )
    if not exact_source_generator_tube_transferred:
        raise ValueError("exact source generator tube must be certified")
    if not _looks_like_sha256(generator_tube_signature):
        raise ValueError("generator_tube_signature must be a lowercase SHA-256")
    try:
        responses = tuple(rectangle_signed_order_responses)
    except TypeError as error:
        raise TypeError(
            "rectangle_signed_order_responses must be a finite sequence"
        ) from error
    expected_orders = center_shell.signed_orders
    actual_orders = tuple(
        response.signed_order
        if isinstance(response, Chapter5WLCSignedOrderResponse)
        else None
        for response in responses
    )
    if actual_orders != expected_orders:
        raise ValueError(
            "rectangle responses must contain each signed order exactly once"
        )
    center_by_order = {
        response.signed_order: response
        for response in center_shell.signed_order_responses
    }
    evaluator_signatures = set()
    for response in responses:
        if not response.response_ball_closed:
            raise ValueError("every rectangle response ball must be closed")
        if response.source_signature != center_shell.source_signature:
            raise ValueError(
                "rectangle and center responses must share one source signature"
            )
        if not _looks_like_sha256(response.evaluator_signature):
            raise ValueError(
                "rectangle evaluator signature must be a lowercase SHA-256"
            )
        evaluator_signatures.add(response.evaluator_signature)
        center = center_by_order[response.signed_order]
        if (
            not math.isfinite(response.diagonal_response_lower)
            or not math.isfinite(response.diagonal_response_upper)
            or response.diagonal_response_lower < 0.0
            or response.diagonal_response_upper
            < response.diagonal_response_lower
        ):
            raise ValueError(
                "rectangle response bounds must be finite and ordered"
            )
        if (
            response.diagonal_response_lower
            > center.diagonal_response_lower
            or response.diagonal_response_upper
            < center.diagonal_response_upper
        ):
            raise ValueError(
                "each rectangle response ball must contain the center ball"
            )
    if len(evaluator_signatures) != 1:
        raise ValueError(
            "rectangle responses must share one evaluator signature"
        )
    rectangle_trace = _outward_sum(
        tuple(response.diagonal_response_upper for response in responses)
    )
    transfer_upper = _derived_transfer_upper(
        center_shell.center_trace_upper,
        rectangle_trace,
    )
    signature = _evidence_signature(
        center_shell=center_shell,
        rectangle_responses=responses,
        low_energy_radius=low_radius,
        high_energy_radius=high_radius,
        generator_tube_signature=generator_tube_signature,
    )
    result = Chapter5WLCDegreeShellSourceTransfer(
        center_shell=center_shell,
        rectangle_signed_order_responses=responses,
        signed_orders=expected_orders,
        source_signature=center_shell.source_signature,
        center_evaluator_signature=center_shell.evaluator_signature,
        rectangle_evaluator_signature=next(iter(evaluator_signatures)),
        low_energy_radius=low_radius,
        high_energy_radius=high_radius,
        center_trace_upper=center_shell.center_trace_upper,
        rectangle_trace_upper=rectangle_trace,
        source_transfer_upper=transfer_upper,
        generator_tube_signature=generator_tube_signature,
        evidence_signature=signature,
        source_rectangle_certified=source_rectangle_certified,
        exact_gaunt_transferred=exact_gaunt_transferred,
        exact_source_generator_tube_transferred=(
            exact_source_generator_tube_transferred
        ),
        every_rectangle_response_ball_closed=True,
        source_rectangle_transferred=True,
        status="chapter5_wlc_degree_shell_source_rectangle_transferred",
    )
    if not result.closed:
        raise RuntimeError("source rectangle transfer did not close")
    return result


def apply_chapter5_wlc_degree_shell_source_transfer(
    center_shell: Chapter5WLCDegreeShellResponse,
    transfer: Chapter5WLCDegreeShellSourceTransfer,
) -> Chapter5WLCDegreeShellResponse:
    """Attach a closed source transfer to its immutable center shell."""

    if not isinstance(transfer, Chapter5WLCDegreeShellSourceTransfer):
        raise TypeError("transfer must be a degree-shell source transfer")
    if not transfer.closed:
        raise ValueError("transfer must be closed")
    if center_shell != transfer.center_shell:
        raise ValueError("transfer must refer to the supplied center shell")
    return assemble_chapter5_wlc_degree_shell_response(
        shell_degree=center_shell.shell_degree,
        requested_maximum_degree=center_shell.requested_maximum_degree,
        represented_maximum_degree=center_shell.represented_maximum_degree,
        polar_quadrature_order=center_shell.polar_quadrature_order,
        azimuthal_quadrature_order=center_shell.azimuthal_quadrature_order,
        precision_bits=center_shell.precision_bits,
        signed_order_responses=center_shell.signed_order_responses,
        source_transfer_upper=transfer.source_transfer_upper,
        source_rectangle_transferred=True,
        source_transfer_evidence_signature=transfer.evidence_signature,
    )


def extract_chapter5_wlc_rectangle_signed_order_responses(
    *,
    interval_response_atlas: object,
    mode_degrees: object,
    shell_degree: int,
    source_signature: str,
    evaluator_signature: str,
) -> tuple[Chapter5WLCSignedOrderResponse, ...]:
    """Extract shell diagonals from closed interval blocks.

    The enclosing response blocks can remain useful even when a curvature
    certificate for the complete interval atlas is too wide.  Consequently
    this extractor requires every relevant response block to be closed but
    does not require ``interval_response_atlas.closed``.
    """

    if not _looks_like_sha256(source_signature):
        raise ValueError("source_signature must be a lowercase SHA-256")
    if not _looks_like_sha256(evaluator_signature):
        raise ValueError("evaluator_signature must be a lowercase SHA-256")
    if isinstance(shell_degree, bool) or not isinstance(shell_degree, int):
        raise TypeError("shell_degree must be an even integer")
    degree = int(shell_degree)
    if degree <= 0 or degree % 2:
        raise ValueError("shell_degree must be a positive even integer")
    degrees = np.asarray(mode_degrees, dtype=int)
    if degrees.ndim != 1 or len(degrees) < 2:
        raise ValueError("mode_degrees must contain the interval basis")
    try:
        atlas_orders = tuple(
            int(value) for value in interval_response_atlas.signed_orders
        )
        blocks = tuple(interval_response_atlas.response_blocks)
    except (AttributeError, TypeError) as error:
        raise TypeError(
            "interval_response_atlas must expose orders and response blocks"
        ) from error
    block_by_order = {int(block.signed_order): block for block in blocks}
    if (
        len(block_by_order) != len(blocks)
        or tuple(sorted(block_by_order)) != atlas_orders
    ):
        raise ValueError(
            "interval atlas must contain each signed-order block exactly once"
        )
    responses = []
    for order in range(-degree, degree + 1):
        block = block_by_order.get(order)
        if block is None or not bool(getattr(block, "closed", False)):
            raise ValueError(
                "each shell signed order needs one closed interval block"
            )
        field_indices = np.asarray(block.field_indices, dtype=int)
        if (
            field_indices.ndim != 1
            or np.any(field_indices < 0)
            or np.any(field_indices + 1 >= len(degrees))
        ):
            raise ValueError("interval field indices are incompatible")
        locations = np.flatnonzero(degrees[field_indices + 1] == degree)
        if len(locations) != 1:
            raise ValueError(
                "each shell signed order needs one diagonal interval response"
            )
        location = int(locations[0])
        try:
            ball = block.matrix_balls[location][location]
            lower = float(ball.lower())
            upper = float(ball.upper())
            radius = float(ball.rad())
            closed = bool(ball.is_finite())
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise ValueError(
                "each rectangle diagonal response must be one Arb ball"
            ) from error
        responses.append(
            Chapter5WLCSignedOrderResponse(
                signed_order=order,
                diagonal_response_lower=lower,
                diagonal_response_upper=upper,
                interval_radius=radius,
                response_ball_closed=closed,
                source_signature=source_signature,
                evaluator_signature=evaluator_signature,
            )
        )
    return tuple(responses)
