from __future__ import annotations

import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_matrix_direction import (
    evaluate_chapter6_arb_fixed_mass_matrix_direction_jet,
    evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is not installed",
)


def test_interval_matrix_direction_preserves_exact_scalar_fixed_mass_path():
    arb, arb_mat, _ = _load_flint()
    direction = arb_mat(1, 1)
    direction[0, 0] = arb("-1.0", "0.1")
    ratio = math.exp(-1.0)
    activity = 0.2
    target = activity * ratio / (1.0 - ratio) ** 2

    result = evaluate_chapter6_arb_fixed_mass_matrix_direction_jet(
        generator=np.array([[-1.0]]),
        direction_matrix_ball=direction,
        lambda_effective=0.0,
        activity_prefactor=activity,
        target_molecular_density=target,
        spectral_gap_lower=0.9,
        length_cutoff=200,
        precision_bits=128,
        exact_infinite_length=True,
    )

    assert result.closed
    assert result.direction_matrix_interval_certified
    assert result.infinite_length_sum_certified
    assert result.mass_susceptibility_lower <= float(
        result.mass_susceptibility_ball.lower()
    )
    assert result.mass_susceptibility_lower > 0.0
    assert len(result.generator_coefficient_blocks) == 5
    assert result.multiplier_derivative_balls[1].contains(-1.0)
    for derivative in result.multiplier_derivative_balls[2:]:
        assert derivative.contains(0.0)
    assert result.normalized_second_derivative_ball.is_finite()
    assert result.normalized_second_derivative_ball.contains(0.0)
    assert result.normalized_third_derivative_ball.is_finite()
    assert result.normalized_third_derivative_ball.contains(0.0)
    assert result.normalized_fourth_derivative_ball.contains(0.0)
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_interval_base_generator_continues_the_fixed_mass_direction_path():
    arb, arb_mat, _ = _load_flint()
    base = arb_mat(1, 1)
    base[0, 0] = arb("-1.0", "0.01")
    direction = arb_mat(1, 1)
    direction[0, 0] = arb("-1.0", "0.1")
    ratio = math.exp(-1.0)
    activity = 0.2
    target = activity * ratio / (1.0 - ratio) ** 2

    result = evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base(
        base_generator_ball=base,
        direction_matrix_ball=direction,
        activity_ball=arb(str(activity)),
        target_molecular_density_ball=arb(str(target)),
        spectral_gap_lower=0.8,
        length_cutoff=200,
        precision_bits=128,
    )

    assert result.closed
    assert result.base_mass_enclosed
    assert result.mass_susceptibility_lower <= float(
        result.mass_susceptibility_ball.lower()
    )
    assert result.mass_susceptibility_lower > 0.0
    assert result.direction_matrix_interval_certified
    assert result.normalized_second_derivative_ball.is_finite()
    assert result.normalized_second_derivative_ball.contains(0.0)
    assert result.normalized_third_derivative_ball.is_finite()
    assert result.normalized_third_derivative_ball.contains(0.0)
    assert result.normalized_fourth_derivative_ball.contains(0.0)
