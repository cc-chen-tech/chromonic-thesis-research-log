from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_jet,
    evaluate_chapter6_arb_source_correlated_one_high_jet,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for Arb correlated-response tests",
)


def _diagonal(values, arb_mat):
    matrix = arb_mat(len(values), len(values))
    for index, value in enumerate(values):
        matrix[index, index] = value
    return matrix


def test_arb_correlated_one_high_jet_encloses_commuting_exact_derivative():
    arb, arb_mat, _ = _load_flint()
    common_slope = 0.1
    high_slope = 0.2
    activity = 0.8
    density = 2.3
    blocks = (
        _diagonal((arb("-0.7"), arb("-1.4")), arb_mat),
        _diagonal((arb(str(common_slope)), arb(0)), arb_mat),
        _diagonal((arb(0), arb(0)), arb_mat),
        _diagonal((arb(0), arb(0)), arb_mat),
    )
    high = _diagonal((arb(str(high_slope)), arb(0)), arb_mat)

    result = evaluate_chapter6_arb_correlated_one_high_jet(
        generator_coefficient_blocks=blocks,
        high_direction_ball=high,
        activity_ball=arb(str(activity)),
        molecular_density_ball=arb(str(density)),
        spectral_gap_lower=0.7,
        precision_bits=128,
    )

    transfer = math.exp(-0.7)
    fourth_moment = (
        transfer
        * (
            1.0
            + 11.0 * transfer
            + 11.0 * transfer**2
            + transfer**3
        )
        / (1.0 - transfer) ** 5
    )
    third = (
        activity
        * high_slope
        * common_slope**3
        * fourth_moment
        / density
    )
    assert result.closed
    assert result.normalized_one_high_third_derivative_ball.contains(third)
    assert result.infinite_length_sum_certified
    assert result.high_multiplier_derivatives_required == 0
    assert not result.fixed_mass_tensor_certified


def test_arb_correlated_one_high_jet_rejects_nonpositive_gap():
    arb, arb_mat, _ = _load_flint()
    blocks = tuple(
        _diagonal((arb("-0.7"), arb("-1.4")), arb_mat)
        for _ in range(4)
    )

    with pytest.raises(ValueError, match="spectral_gap_lower"):
        evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=blocks,
            high_direction_ball=_diagonal((arb(1), arb(0)), arb_mat),
            activity_ball=arb(1),
            molecular_density_ball=arb(1),
            spectral_gap_lower=0.0,
            precision_bits=128,
        )


def test_arb_source_correlated_one_high_jet_uses_fixed_mass_common_path():
    generator = [[-0.7, 0.0], [0.0, -1.4]]
    common = [[-0.1, 0.0], [0.0, 0.0]]
    high = [[-0.2, 0.0], [0.0, 0.0]]
    fixed_mass = evaluate_chapter6_arb_fixed_mass_p2_jet(
        generator=generator,
        p2_gaunt_matrix=common,
        interaction_weight=1.0,
        lambda_effective=0.0,
        activity_prefactor=0.8,
        target_molecular_density=(
            0.8 * math.exp(-0.7) / (1.0 - math.exp(-0.7)) ** 2
        ),
        spectral_gap_lower=0.7,
        length_cutoff=160,
        precision_bits=128,
    )

    result = evaluate_chapter6_arb_source_correlated_one_high_jet(
        generator=generator,
        common_gaunt_matrix=common,
        common_interaction_weight=1.0,
        high_gaunt_matrix=high,
        high_interaction_weight=1.0,
        fixed_mass_jet=fixed_mass,
        activity_prefactor=0.8,
        target_molecular_density=(
            0.8 * math.exp(-0.7) / (1.0 - math.exp(-0.7)) ** 2
        ),
        spectral_gap_lower=0.7,
        precision_bits=128,
    )

    assert fixed_mass.closed
    assert result.closed
    assert result.high_multiplier_derivatives_required == 0
    assert result.normalized_one_high_third_derivative_ball.is_finite()
