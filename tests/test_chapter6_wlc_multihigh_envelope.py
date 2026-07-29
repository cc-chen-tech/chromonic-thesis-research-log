from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_factorized_sector,
    evaluate_chapter6_multihigh_normalized_target,
    evaluate_chapter6_p10_split_multihigh_budget,
    evaluate_chapter6_two_high_fixed_slot_block,
)


Q_HIGH = 0.248412029829757
TARGET = 2701.73608171408


def test_normalized_targets_reduce_infinite_multihigh_sum_to_three_constants():
    targets = tuple(
        evaluate_chapter6_multihigh_normalized_target(
            high_multiplicity=multiplicity,
            high_generator_square_sum_upper=Q_HIGH,
            mixed_fourth_target=TARGET,
            onsager_high_square_tail_enclosed=True,
        )
        for multiplicity in (2, 3, 4)
    )

    assert all(result.closed for result in targets)
    assert 4440.0 < targets[0].maximum_normalized_response_constant < 4441.0
    assert 10910.0 < targets[1].maximum_normalized_response_constant < 10911.0
    assert 43782.0 < targets[2].maximum_normalized_response_constant < 43783.0


def test_factorized_two_high_sector_closes_below_normalized_threshold():
    result = evaluate_chapter6_multihigh_factorized_sector(
        high_multiplicity=2,
        normalized_fixed_slot_response_constant=4000.0,
        high_generator_square_sum_upper=Q_HIGH,
        mixed_fourth_target=TARGET,
        normalized_comparison_enclosed=True,
        onsager_high_square_tail_enclosed=True,
    )

    assert result.closed
    assert result.sector_frobenius_upper < TARGET
    assert result.factorized_multihigh_sector_certified
    assert not result.continuum_source_enclosed


def test_factorized_two_high_sector_fails_budget_above_threshold():
    result = evaluate_chapter6_multihigh_factorized_sector(
        high_multiplicity=2,
        normalized_fixed_slot_response_constant=5000.0,
        high_generator_square_sum_upper=Q_HIGH,
        mixed_fourth_target=TARGET,
        normalized_comparison_enclosed=True,
        onsager_high_square_tail_enclosed=True,
    )

    assert not result.closed
    assert not result.factorized_multihigh_sector_certified


def test_two_high_fixed_slot_block_uses_only_one_common_high_argument():
    components = {
        (2, 0, 0, 0, 1): 3.0,
        (1, 1, 0, 0, 1): 4.0,
        (0, 0, 0, 0, 3): 1000.0,
        (1, 0, 0, 0, 2): 1000.0,
        (3, 0, 0, 0, 0): 1000.0,
    }

    result = evaluate_chapter6_two_high_fixed_slot_block(
        component_absolute_uppers=components,
        common_high_axis=4,
    )

    assert result.closed
    assert result.low_dimension == 4
    assert result.selected_component_count == 2
    assert result.fixed_slot_frobenius_upper > (3.0**2 + 2.0 * 4.0**2) ** 0.5
    assert result.fixed_slot_frobenius_upper < 6.4032


def test_two_high_fixed_slot_block_rejects_non_cubic_multi_index():
    try:
        evaluate_chapter6_two_high_fixed_slot_block(
            component_absolute_uppers={(1, 0, 0, 0, 1): 1.0},
            common_high_axis=4,
        )
    except ValueError as error:
        assert "sum to three" in str(error)
    else:
        raise AssertionError("non-cubic component should be rejected")


def test_p10_split_c4_budget_uses_orthogonal_block_multiplicities():
    result = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=4,
        p10_generator_square=0.09,
        tail_generator_square_sum_upper=0.16,
        tail_normalized_response_constant=5.0,
        p10_block_normalized_response_constants=(7.0, 11.0, 13.0, 17.0),
        mixed_fourth_target=100.0,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=True,
    )

    expected = (
        5.0 * 0.16**2,
        7.0 * math.sqrt(4.0) * 0.09**0.5 * 0.16**1.5,
        11.0 * math.sqrt(6.0) * 0.09 * 0.16,
        13.0 * math.sqrt(4.0) * 0.09**1.5 * 0.16**0.5,
        17.0 * 0.09**2,
    )
    assert result.low_slot_count == 0
    assert result.block_slot_multiplicities == (1, 4, 6, 4, 1)
    assert result.block_sector_frobenius_uppers == pytest.approx(expected)
    assert result.combined_sector_frobenius_upper == pytest.approx(
        math.sqrt(sum(value * value for value in expected))
    )
    assert result.closed


def test_p10_split_c3_budget_counts_the_marked_low_slot():
    result = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=3,
        p10_generator_square=0.09,
        tail_generator_square_sum_upper=0.16,
        tail_normalized_response_constant=5.0,
        p10_block_normalized_response_constants=(7.0, 11.0, 13.0),
        mixed_fourth_target=100.0,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=True,
    )

    assert result.low_slot_count == 1
    assert result.block_slot_multiplicities == (4, 12, 12, 4)
    assert result.closed


def test_p10_split_c2_budget_counts_two_marked_low_slots():
    result = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=2,
        p10_generator_square=0.08,
        tail_generator_square_sum_upper=0.32,
        tail_normalized_response_constant=0.5,
        p10_block_normalized_response_constants=(0.25, 0.125),
        mixed_fourth_target=100.0,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=True,
    )

    assert result.low_slot_count == 2
    assert result.block_slot_multiplicities == (6, 12, 6)
    assert len(result.block_sector_frobenius_uppers) == 3
    assert result.closed
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_p10_split_budget_rejects_incomplete_block_data():
    with pytest.raises(ValueError, match="one constant for every P10 count"):
        evaluate_chapter6_p10_split_multihigh_budget(
            high_multiplicity=4,
            p10_generator_square=0.09,
            tail_generator_square_sum_upper=0.16,
            tail_normalized_response_constant=5.0,
            p10_block_normalized_response_constants=(7.0, 11.0),
            mixed_fourth_target=100.0,
            tail_sector_enclosed=True,
            every_p10_block_enclosed=True,
        )
