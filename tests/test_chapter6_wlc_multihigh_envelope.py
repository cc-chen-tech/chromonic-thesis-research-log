from __future__ import annotations

from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_factorized_sector,
    evaluate_chapter6_multihigh_normalized_target,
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
