from __future__ import annotations

import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_fixed_mass_one_high_transport import (
    evaluate_chapter6_fixed_mass_multiplier_lipschitz,
    evaluate_chapter6_fixed_mass_p242_plus_cross_assessment,
    evaluate_chapter6_three_shell_fixed_mass_direction_majorants,
)


def test_fixed_mass_multiplier_is_one_lipschitz_in_operator_norm():
    result = evaluate_chapter6_fixed_mass_multiplier_lipschitz(
        direction_operator_norm=1.7,
    )

    assert result.closed
    assert result.multiplier_derivative_bound == 1.7
    assert result.loewner_order_consumed
    assert result.mass_monotonicity_consumed
    assert not result.continuum_source


def test_three_shell_majorants_preserve_the_harmonic_zeros():
    result = evaluate_chapter6_three_shell_fixed_mass_direction_majorants(
        operator_ball_radius=0.01,
    )

    expected_common = np.array(
        (
            (2.0, 1.0, 0.0),
            (1.0, 2.0, 1.0),
            (0.0, 1.0, 2.0),
        )
    )
    expected_high = np.array(
        (
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
        )
    )
    assert result.closed
    assert np.array_equal(result.common_direction_majorant, expected_common)
    assert np.array_equal(result.high_direction_majorant, expected_high)
    assert np.array_equal(
        result.base_ball_displacement_majorant,
        0.01 * expected_common,
    )
    assert result.p2468_bandwidth_certified
    assert result.p242_plus_selection_zeros_certified


def test_p242_plus_cross_assessment_closes_only_the_exterior_cross_gate():
    result = evaluate_chapter6_fixed_mass_p242_plus_cross_assessment(
        fixed_mass_cross_upper=0.0095,
        maximum_cross_response=0.021,
        comparison_majorant_enclosed=True,
        authoritative_source_evaluated=True,
    )

    assert result.closed
    assert result.fixed_mass_p242_plus_cross_certified
    assert result.fixed_mass_exterior_cross_target_met
    assert result.target_margin == pytest.approx(0.0115)
    assert not result.fixed_mass_tensor_certified
    assert not result.componentwise_correction_localized
    assert not result.continuum_source
    assert not result.continuum_coercivity
    assert not result.full_sphere


def test_p242_plus_cross_assessment_fails_closed_at_the_target():
    result = evaluate_chapter6_fixed_mass_p242_plus_cross_assessment(
        fixed_mass_cross_upper=0.021,
        maximum_cross_response=0.021,
        comparison_majorant_enclosed=True,
        authoritative_source_evaluated=True,
    )

    assert result.audited
    assert not result.closed
    assert not result.fixed_mass_p242_plus_cross_certified
    assert not result.fixed_mass_exterior_cross_target_met


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for Arb shell-majorant tests",
)
def test_arb_block_majorant_encloses_a_commuting_exact_response():
    from chromonic.chapter6_wlc_fixed_mass_one_high_transport import (
        evaluate_chapter6_arb_block_one_high_first_response_majorant,
    )

    base = np.diag((-0.7, -1.4))
    common = np.diag((0.1, 0.0))
    high = np.diag((0.2, 0.0))
    result = evaluate_chapter6_arb_block_one_high_first_response_majorant(
        base_comparison_matrix=base,
        common_direction_block_norm_matrix=common,
        high_direction_block_norm_matrix=high,
        endpoint_block_index=0,
        activity_prefactor=0.8,
        molecular_density=2.3,
        precision_bits=128,
    )

    ratio = math.exp(-0.7)
    exact = (
        0.8
        * 0.2
        * 0.1
        * ratio
        * (1.0 + ratio)
        / ((1.0 - ratio) ** 3 * 2.3)
    )
    assert result.closed
    assert result.fixed_mass_cross_response_ball.contains(exact)
    assert result.fixed_mass_cross_response_upper >= exact
    assert result.block_dyson_majorant_enclosed
    assert result.infinite_length_sum_certified
    assert not result.fixed_mass_tensor_certified


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for Arb shell-majorant tests",
)
def test_arb_block_majorant_rejects_a_nondecaying_comparison():
    from chromonic.chapter6_wlc_fixed_mass_one_high_transport import (
        evaluate_chapter6_arb_block_one_high_first_response_majorant,
    )

    with pytest.raises(ValueError, match="must decay"):
        evaluate_chapter6_arb_block_one_high_first_response_majorant(
            base_comparison_matrix=np.diag((0.0, -1.4)),
            common_direction_block_norm_matrix=np.eye(2),
            high_direction_block_norm_matrix=np.eye(2),
            endpoint_block_index=0,
            activity_prefactor=0.8,
            molecular_density=2.3,
            precision_bits=128,
        )

