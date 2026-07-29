from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import math

import pytest

from chromonic.chapter5_wlc_degree_resolved_tail import (
    Chapter5WLCSignedOrderResponse,
    assemble_chapter5_wlc_degree_shell_response,
)


def _signed_order_response(
    signed_order: int,
    *,
    lower: float = 0.01,
    upper: float = 0.02,
    interval_radius: float = 1e-12,
    source_signature: str = "a" * 64,
    evaluator_signature: str = "b" * 64,
    closed: bool = True,
) -> Chapter5WLCSignedOrderResponse:
    return Chapter5WLCSignedOrderResponse(
        signed_order=signed_order,
        diagonal_response_lower=lower,
        diagonal_response_upper=upper,
        interval_radius=interval_radius,
        response_ball_closed=closed,
        source_signature=source_signature,
        evaluator_signature=evaluator_signature,
    )


def _shell(
    degree: int = 2,
    *,
    responses=None,
    requested_maximum_degree: int = 2,
    represented_maximum_degree: int = 2,
    polar_quadrature_order: int = 12,
    azimuthal_quadrature_order: int = 36,
    source_rectangle_transferred: bool = False,
    source_transfer_upper: float = 0.0,
    source_transfer_evidence_signature: str | None = None,
):
    if responses is None:
        responses = tuple(
            _signed_order_response(order)
            for order in range(-degree, degree + 1)
        )
    return assemble_chapter5_wlc_degree_shell_response(
        shell_degree=degree,
        requested_maximum_degree=requested_maximum_degree,
        represented_maximum_degree=represented_maximum_degree,
        polar_quadrature_order=polar_quadrature_order,
        azimuthal_quadrature_order=azimuthal_quadrature_order,
        precision_bits=128,
        signed_order_responses=responses,
        source_transfer_upper=source_transfer_upper,
        source_rectangle_transferred=source_rectangle_transferred,
        source_transfer_evidence_signature=(
            source_transfer_evidence_signature
        ),
    )


def test_shell_assembles_a_directed_trace_without_accepting_a_summary_total():
    responses = tuple(
        _signed_order_response(
            order,
            lower=0.01 * (order + 3),
            upper=0.02 * (order + 3),
        )
        for order in range(-2, 3)
    )
    shell = _shell(responses=responses)

    assert shell.closed
    assert shell.finite_center_enclosed
    assert shell.signed_orders == (-2, -1, 0, 1, 2)
    assert shell.center_trace_upper >= sum(
        response.diagonal_response_upper for response in responses
    )
    assert math.nextafter(shell.center_trace_upper, -math.inf) <= sum(
        response.diagonal_response_upper for response in responses
    )
    assert shell.rectangle_trace_upper == shell.center_trace_upper
    assert not shell.source_rectangle_transferred
    assert not shell.rectangle_enclosed
    assert shell.status == "chapter5_wlc_degree_shell_center_enclosed"


def test_shell_can_bind_an_independent_source_rectangle_transfer():
    shell = _shell(
        source_rectangle_transferred=True,
        source_transfer_upper=0.003,
        source_transfer_evidence_signature="c" * 64,
    )

    assert shell.closed
    assert shell.rectangle_enclosed
    assert shell.source_transfer_upper == 0.003
    assert shell.rectangle_trace_upper >= shell.center_trace_upper + 0.003
    assert (
        shell.status
        == "chapter5_wlc_degree_shell_source_rectangle_enclosed"
    )


@pytest.mark.parametrize(
    "responses, message",
    [
        (
            tuple(_signed_order_response(order) for order in range(-2, 2)),
            "each signed order",
        ),
        (
            tuple(_signed_order_response(order) for order in range(-2, 3))
            + (_signed_order_response(2),),
            "each signed order",
        ),
        (
            tuple(
                _signed_order_response(order)
                for order in reversed(range(-2, 3))
            ),
            "each signed order",
        ),
        (
            tuple(
                _signed_order_response(
                    order,
                    evaluator_signature=(
                        "c" * 64 if order == 1 else "b" * 64
                    ),
                )
                for order in range(-2, 3)
            ),
            "evaluator signature",
        ),
        (
            tuple(
                _signed_order_response(
                    order,
                    source_signature=(
                        "c" * 64 if order == 1 else "a" * 64
                    ),
                )
                for order in range(-2, 3)
            ),
            "source signature",
        ),
        (
            tuple(
                _signed_order_response(
                    order,
                    closed=order != 1,
                )
                for order in range(-2, 3)
            ),
            "closed response ball",
        ),
    ],
)
def test_shell_rejects_bad_signed_order_evidence(responses, message):
    with pytest.raises(ValueError, match=message):
        _shell(responses=responses)


@pytest.mark.parametrize("degree", [1, 3, 0, -2])
def test_shell_rejects_invalid_shell_degree(degree):
    with pytest.raises(ValueError, match="shell_degree"):
        _shell(degree=degree, responses=())


def test_shell_rejects_requested_and_represented_degree_mismatch():
    with pytest.raises(ValueError, match="represented maximum degree"):
        _shell(
            requested_maximum_degree=4,
            represented_maximum_degree=2,
        )


def test_shell_rejects_insufficient_quadrature():
    with pytest.raises(ValueError, match="quadrature schedule"):
        _shell(
            polar_quadrature_order=11,
            azimuthal_quadrature_order=36,
        )


@pytest.mark.parametrize(
    "response, message",
    [
        (
            _signed_order_response(
                0,
                lower=-0.01,
            ),
            "response bounds",
        ),
        (
            _signed_order_response(
                0,
                upper=float("nan"),
            ),
            "response bounds",
        ),
        (
            _signed_order_response(
                0,
                interval_radius=float("inf"),
            ),
            "interval radius",
        ),
    ],
)
def test_shell_rejects_nonfinite_or_invalid_response_balls(
    response,
    message,
):
    responses = tuple(
        response if order == 0 else _signed_order_response(order)
        for order in range(-2, 3)
    )
    with pytest.raises(ValueError, match=message):
        _shell(responses=responses)


def test_shell_rejects_center_only_data_marked_as_rectangle_evidence():
    with pytest.raises(ValueError, match="source transfer evidence"):
        _shell(
            source_rectangle_transferred=True,
            source_transfer_upper=0.003,
        )


def test_shell_rejects_transfer_signature_without_transfer_flag():
    with pytest.raises(ValueError, match="source transfer evidence"):
        _shell(
            source_transfer_evidence_signature="c" * 64,
        )


def test_shell_evidence_is_immutable():
    response = _signed_order_response(0)
    with pytest.raises(FrozenInstanceError):
        response.signed_order = 1

    shell = _shell()
    with pytest.raises(FrozenInstanceError):
        shell.center_trace_upper = 0.0
    assert isinstance(shell.signed_order_responses, tuple)

    changed = replace(
        shell.signed_order_responses[0],
        evaluator_signature="c" * 64,
    )
    with pytest.raises(ValueError, match="evaluator signature"):
        _shell(
            responses=(changed, *shell.signed_order_responses[1:]),
        )


def test_shell_closed_property_revalidates_the_transfer_signature():
    shell = _shell(
        source_rectangle_transferred=True,
        source_transfer_upper=0.003,
        source_transfer_evidence_signature="c" * 64,
    )

    assert shell.closed
    assert not replace(
        shell,
        source_transfer_evidence_signature="not-a-sha",
    ).closed
