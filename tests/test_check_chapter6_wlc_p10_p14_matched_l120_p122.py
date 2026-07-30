from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, localcontext
import math

import pytest

from scripts import (
    check_chapter6_wlc_p10_p14_matched_l120_p122 as checker,
)


def test_field_linf_arb_upper_encloses_each_weighted_term():
    coefficients = (0.1, -0.2, 0.3)
    degrees = (2, 4, 6)
    upper, enclosed = checker._arb_field_linf_upper(
        coefficients,
        degrees,
        precision_bits=128,
    )
    with localcontext() as context:
        context.prec = 80
        reference = sum(
            abs(Decimal.from_float(coefficient))
            * Decimal(2 * degree + 1).sqrt()
            for coefficient, degree in zip(coefficients, degrees)
        )

    assert enclosed
    assert math.isfinite(upper)
    assert Decimal.from_float(upper) >= reference


def test_exterior_arb_upper_encloses_complete_expression():
    values = {
        "next_degree": 122,
        "persistence_length": 9.999999999999998,
        "field_linf_upper": 0.12345678901234566,
        "lambda_effective": 0.3333333333333333,
        "generator_displacement_upper": 0.0000000000000003,
        "lambda_displacement_upper": 0.0000000000000002,
    }
    upper, enclosed = checker._arb_exterior_upper(
        **values,
        precision_bits=256,
    )
    with localcontext() as context:
        context.prec = 100
        degree = Decimal(values["next_degree"])
        reference = (
            -degree
            * (degree + 1)
            / (
                Decimal(2)
                * Decimal.from_float(values["persistence_length"])
            )
            + Decimal.from_float(values["field_linf_upper"])
            - Decimal.from_float(values["lambda_effective"])
            + Decimal.from_float(values["generator_displacement_upper"])
            + Decimal.from_float(values["lambda_displacement_upper"])
        )

    assert enclosed
    assert Decimal.from_float(upper) >= reference


def test_smoke_result_closes_matched_p10_p14_only(capsys):
    result = checker._evaluate_smoke_result()

    assert checker._failed_gate(result, expected_full=False) is None
    assert result.finite_maximum_degree == 120
    assert result.exterior_minimum_degree == 122
    assert result.retained_shell_count == 3
    assert result.high_degrees == (10, 12, 14)
    assert result.every_common_and_high_block_norm_enclosed
    assert result.every_marked_tail_path_enclosed
    assert result.every_matched_sector_certified
    assert all(
        combined < result.mixed_fourth_target
        for combined in result.combined_frobenius_uppers
    )
    assert not result.p16_and_higher_degree_tail_summed
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "every_matched_sector_certified=1" in output
    assert "every_marked_tail_path_enclosed=1" in output
    assert "p16_and_higher_degree_tail_summed=0" in output


def test_smoke_result_can_limit_transport_to_p10():
    result = checker._evaluate_smoke_result((10,))

    assert checker._failed_gate(
        result,
        expected_full=False,
        expected_high_degrees=(10,),
    ) is None
    assert result.retained_shell_count == 1
    assert result.high_degrees == (10,)
    assert len(result.combined_frobenius_uppers) == 1
    assert result.every_matched_sector_certified
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed


def test_checker_rejects_continuum_claim_promotion():
    result = replace(
        checker._evaluate_smoke_result(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(
        result,
        expected_full=False,
    ) == "claim_boundary"


def test_matched_degree_domain_accepts_the_complete_direct_band():
    assert checker._validated_matched_high_degrees(
        (12, 16, 120),
    ) == (12, 16, 120)

    for invalid in ((11,), (12, 12), (16, 12), (8,), (242,)):
        with pytest.raises((TypeError, ValueError)):
            checker._validated_matched_high_degrees(invalid)
