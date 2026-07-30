import math

import pytest

from chromonic.chapter5_wlc_high_tail_targets import (
    evaluate_chapter5_wlc_factorized_high_sector,
    evaluate_chapter5_wlc_high_tail_targets,
)


def test_chapter5_high_tail_targets_reduce_all_four_multiplicities():
    result = evaluate_chapter5_wlc_high_tail_targets(
        molecular_density=2.365513476625477,
        minimum_high_degree=12,
        low_variation_coefficient_budget=46.5,
    )

    assert result.closed
    assert result.minimum_high_degree == 12
    assert result.high_generator_square_sum_upper > 0.0
    assert tuple(row.high_multiplicity for row in result.targets) == (
        1,
        2,
        3,
        4,
    )
    for row in result.targets:
        expected = math.sqrt(
            math.comb(4, row.high_multiplicity)
        ) * result.high_generator_square_sum_upper ** (row.high_multiplicity / 2.0)
        assert row.normalized_sector_factor_upper >= expected
        assert (
            row.maximum_normalized_response_constant
            * row.normalized_sector_factor_upper
            <= result.low_variation_coefficient_budget
        )
    assert not result.one_high_sector_certified
    assert not result.multihigh_sectors_certified
    assert not result.finite_low_ball_certified
    assert not result.continuum_source_enclosed


def test_chapter5_high_tail_targets_shrink_when_high_sector_starts_later():
    early = evaluate_chapter5_wlc_high_tail_targets(
        molecular_density=2.365,
        minimum_high_degree=12,
        low_variation_coefficient_budget=40.0,
    )
    late = evaluate_chapter5_wlc_high_tail_targets(
        molecular_density=2.365,
        minimum_high_degree=20,
        low_variation_coefficient_budget=40.0,
    )

    assert late.high_generator_square_sum_upper < early.high_generator_square_sum_upper
    assert all(
        right.maximum_normalized_response_constant
        > left.maximum_normalized_response_constant
        for left, right in zip(early.targets, late.targets)
    )


@pytest.mark.parametrize(
    "replacement",
    (
        {"molecular_density": 0.0},
        {"minimum_high_degree": 11},
        {"minimum_high_degree": 2},
        {"low_variation_coefficient_budget": -1.0},
    ),
)
def test_chapter5_high_tail_targets_reject_invalid_inputs(replacement):
    arguments = {
        "molecular_density": 2.365,
        "minimum_high_degree": 12,
        "low_variation_coefficient_budget": 40.0,
    }
    arguments.update(replacement)

    with pytest.raises((TypeError, ValueError)):
        evaluate_chapter5_wlc_high_tail_targets(**arguments)


def test_chapter5_factorized_high_sector_consumes_only_closed_comparison():
    result = evaluate_chapter5_wlc_factorized_high_sector(
        molecular_density=2.365513476625477,
        minimum_high_degree=12,
        low_variation_coefficient_budget=46.5,
        high_multiplicity=2,
        normalized_fixed_slot_response_constant=10.0,
        normalized_comparison_enclosed=True,
    )

    assert result.closed
    assert result.target.high_multiplicity == 2
    assert result.sector_frobenius_upper < 46.5
    assert result.target_margin_factor > 1.0
    assert result.normalized_comparison_enclosed
    assert result.factorized_high_sector_certified
    assert not result.finite_low_ball_certified
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_chapter5_factorized_high_sector_fails_closed_without_uniform_proof():
    result = evaluate_chapter5_wlc_factorized_high_sector(
        molecular_density=2.365513476625477,
        minimum_high_degree=12,
        low_variation_coefficient_budget=46.5,
        high_multiplicity=1,
        normalized_fixed_slot_response_constant=0.01,
        normalized_comparison_enclosed=False,
    )

    assert result.sector_budget_positive
    assert not result.factorized_high_sector_certified
    assert not result.closed
    assert result.status == "chapter5_wlc_factorized_high_sector_open"


def test_chapter5_factorized_high_sector_rejects_constant_above_target():
    result = evaluate_chapter5_wlc_factorized_high_sector(
        molecular_density=2.365513476625477,
        minimum_high_degree=12,
        low_variation_coefficient_budget=46.5,
        high_multiplicity=4,
        normalized_fixed_slot_response_constant=1e6,
        normalized_comparison_enclosed=True,
    )

    assert not result.sector_budget_positive
    assert not result.factorized_high_sector_certified
    assert not result.closed


@pytest.mark.parametrize(
    "replacement",
    (
        {"high_multiplicity": 0},
        {"high_multiplicity": 5},
        {"normalized_fixed_slot_response_constant": 0.0},
        {"normalized_comparison_enclosed": 1},
    ),
)
def test_chapter5_factorized_high_sector_rejects_invalid_inputs(replacement):
    arguments = {
        "molecular_density": 2.365513476625477,
        "minimum_high_degree": 12,
        "low_variation_coefficient_budget": 46.5,
        "high_multiplicity": 2,
        "normalized_fixed_slot_response_constant": 10.0,
        "normalized_comparison_enclosed": True,
    }
    arguments.update(replacement)

    with pytest.raises((TypeError, ValueError)):
        evaluate_chapter5_wlc_factorized_high_sector(**arguments)
