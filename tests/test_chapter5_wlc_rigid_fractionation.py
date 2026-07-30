import numpy as np
import pytest

from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)
from chromonic.chapter5_wlc_rigid_fractionation import (
    evaluate_chapter5_wlc_rigid_fractionation_scaling,
)


def test_rigid_fractionation_has_sqrt_mean_and_inverse_sqrt_tail_correction():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    low = evaluate_chapter5_wlc_rigid_fractionation_scaling(asymptote, 100.0)
    high = evaluate_chapter5_wlc_rigid_fractionation_scaling(asymptote, 10000.0)

    assert high.mean_length_ratio / low.mean_length_ratio == pytest.approx(10.0)
    assert (
        high.relative_tail_correction / low.relative_tail_correction
        == pytest.approx(0.1)
    )
    assert low.relative_tail_exponent > 0.0
    assert high.relative_tail_exponent > low.relative_tail_exponent
    assert high.relative_tail_exponent < high.relative_tail_limit


def test_rigid_fractionation_crossover_is_logarithmic():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    low = evaluate_chapter5_wlc_rigid_fractionation_scaling(asymptote, 100.0)
    high = evaluate_chapter5_wlc_rigid_fractionation_scaling(asymptote, 10000.0)
    expected_difference = (
        low.crossover_logarithmic_coefficient * np.log(100.0)
    )

    assert (
        high.leading_crossover_length - low.leading_crossover_length
        == pytest.approx(expected_difference, rel=2e-12)
    )
    assert high.finite_gap_crossover_length > high.leading_crossover_length


def test_crossover_becomes_negligible_relative_to_nematic_mean_length():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    low = evaluate_chapter5_wlc_rigid_fractionation_scaling(asymptote, 1e4)
    high = evaluate_chapter5_wlc_rigid_fractionation_scaling(asymptote, 1e8)

    assert high.crossover_to_nematic_mean_ratio < low.crossover_to_nematic_mean_ratio
    assert high.crossover_to_nematic_mean_ratio < 2e-3
    assert high.mean_length_ratio > 1000.0
