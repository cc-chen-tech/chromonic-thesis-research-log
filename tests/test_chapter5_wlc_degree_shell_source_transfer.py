from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from chromonic.chapter5_wlc_degree_resolved_tail import (
    Chapter5WLCSignedOrderResponse,
    assemble_chapter5_wlc_degree_shell_response,
)
from chromonic.chapter5_wlc_degree_shell_source_transfer import (
    apply_chapter5_wlc_degree_shell_source_transfer,
    certify_chapter5_wlc_degree_shell_source_transfer,
    extract_chapter5_wlc_rectangle_signed_order_responses,
)


def _response(
    order: int,
    *,
    lower: float,
    upper: float,
    evaluator_signature: str,
    source_signature: str = "a" * 64,
    closed: bool = True,
):
    return Chapter5WLCSignedOrderResponse(
        signed_order=order,
        diagonal_response_lower=lower,
        diagonal_response_upper=upper,
        interval_radius=0.5 * (upper - lower),
        response_ball_closed=closed,
        source_signature=source_signature,
        evaluator_signature=evaluator_signature,
    )


def _center_shell():
    responses = tuple(
        _response(
            order,
            lower=0.009,
            upper=0.01,
            evaluator_signature="b" * 64,
        )
        for order in range(-2, 3)
    )
    return assemble_chapter5_wlc_degree_shell_response(
        shell_degree=2,
        requested_maximum_degree=2,
        represented_maximum_degree=2,
        polar_quadrature_order=12,
        azimuthal_quadrature_order=36,
        precision_bits=128,
        signed_order_responses=responses,
    )


def _rectangle_responses(*, source_signature: str = "a" * 64):
    return tuple(
        _response(
            order,
            lower=0.008,
            upper=0.011 + (0.004 if order == 1 else 0.0),
            evaluator_signature="c" * 64,
            source_signature=source_signature,
        )
        for order in range(-2, 3)
    )


def _transfer(**overrides):
    arguments = dict(
        center_shell=_center_shell(),
        rectangle_signed_order_responses=_rectangle_responses(),
        low_energy_radius=0.001195,
        high_energy_radius=0.001695,
        source_rectangle_certified=True,
        exact_gaunt_transferred=True,
        exact_source_generator_tube_transferred=True,
        generator_tube_signature="d" * 64,
    )
    arguments.update(overrides)
    return certify_chapter5_wlc_degree_shell_source_transfer(**arguments)


def test_source_transfer_derives_the_rectangle_trace_from_every_signed_order():
    transfer = _transfer()

    expected_rectangle = sum(
        response.diagonal_response_upper
        for response in transfer.rectangle_signed_order_responses
    )
    assert transfer.closed
    assert transfer.source_rectangle_transferred
    assert transfer.rectangle_trace_upper >= expected_rectangle
    assert math.nextafter(transfer.rectangle_trace_upper, -math.inf) <= (
        expected_rectangle
    )
    assert transfer.source_transfer_upper >= (
        transfer.rectangle_trace_upper
        - transfer.center_trace_upper
    )
    assert len(transfer.evidence_signature) == 64


def test_source_transfer_does_not_miss_a_corner_maximum_away_from_center():
    transfer = _transfer()
    order_one = next(
        response
        for response in transfer.rectangle_signed_order_responses
        if response.signed_order == 1
    )

    assert order_one.diagonal_response_upper == pytest.approx(0.015)
    assert transfer.rectangle_trace_upper > 0.05
    applied = apply_chapter5_wlc_degree_shell_source_transfer(
        transfer.center_shell,
        transfer,
    )
    assert applied.closed
    assert applied.rectangle_enclosed
    assert applied.source_rectangle_transferred
    assert applied.rectangle_trace_upper >= transfer.rectangle_trace_upper
    assert (
        applied.source_transfer_evidence_signature
        == transfer.evidence_signature
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {"source_rectangle_certified": False},
            "source rectangle",
        ),
        (
            {"exact_gaunt_transferred": False},
            "exact Gaunt",
        ),
        (
            {"exact_source_generator_tube_transferred": False},
            "generator tube",
        ),
        (
            {"low_energy_radius": 0.0},
            "low_energy_radius",
        ),
        (
            {"high_energy_radius": float("nan")},
            "high_energy_radius",
        ),
    ],
)
def test_source_transfer_rejects_an_open_prerequisite(overrides, message):
    with pytest.raises((TypeError, ValueError), match=message):
        _transfer(**overrides)


def test_source_transfer_rejects_a_rectangle_ball_not_containing_the_center():
    responses = list(_rectangle_responses())
    responses[0] = _response(
        -2,
        lower=0.0105,
        upper=0.011,
        evaluator_signature="c" * 64,
    )

    with pytest.raises(ValueError, match="contain the center"):
        _transfer(rectangle_signed_order_responses=tuple(responses))


def test_source_transfer_rejects_source_signature_mismatch():
    with pytest.raises(ValueError, match="source signature"):
        _transfer(
            rectangle_signed_order_responses=_rectangle_responses(
                source_signature="e" * 64,
            )
        )


def test_source_transfer_rejects_missing_or_duplicated_signed_orders():
    responses = _rectangle_responses()
    with pytest.raises(ValueError, match="each signed order"):
        _transfer(rectangle_signed_order_responses=responses[:-1])
    with pytest.raises(ValueError, match="each signed order"):
        _transfer(
            rectangle_signed_order_responses=responses + (responses[-1],)
        )


def test_source_transfer_closed_property_rejects_tampered_summary_or_signature():
    transfer = _transfer()

    assert not replace(
        transfer,
        rectangle_trace_upper=0.5 * transfer.rectangle_trace_upper,
    ).closed
    assert not replace(
        transfer,
        evidence_signature="not-a-sha",
    ).closed


def test_rectangle_response_extractor_needs_only_closed_arb_blocks():
    class Ball:
        def lower(self):
            return 0.008

        def upper(self):
            return 0.012

        def rad(self):
            return 0.002

        def is_finite(self):
            return True

    blocks = tuple(
        SimpleNamespace(
            signed_order=order,
            field_indices=(order + 2,),
            matrix_balls=((Ball(),),),
            closed=True,
        )
        for order in range(-2, 3)
    )
    atlas = SimpleNamespace(
        signed_orders=tuple(range(-2, 3)),
        response_blocks=blocks,
        closed=False,
    )

    responses = extract_chapter5_wlc_rectangle_signed_order_responses(
        interval_response_atlas=atlas,
        mode_degrees=(0, 2, 2, 2, 2, 2),
        shell_degree=2,
        source_signature="a" * 64,
        evaluator_signature="c" * 64,
    )

    assert tuple(response.signed_order for response in responses) == tuple(
        range(-2, 3)
    )
    assert all(response.response_ball_closed for response in responses)
