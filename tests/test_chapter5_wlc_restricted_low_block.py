import numpy as np
import pytest

from scripts.check_chapter5_wlc_source_sobolev import _solve_refined_root
from chromonic.chapter5_wlc_restricted_low_block import (
    evaluate_chapter5_wlc_restricted_susceptibility_block,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


@pytest.fixture(scope="module")
def baseline_l12_phase():
    return _solve_refined_root(12, None).result.nematic


def test_restricted_low_block_matches_full_schur_principal_block(
    baseline_l12_phase,
):
    steps = (3e-6, 1e-6)
    full = evaluate_chapter6_fixed_density_susceptibility_block(
        baseline_l12_phase,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        jacobian_steps=steps,
    )
    restricted = evaluate_chapter5_wlc_restricted_susceptibility_block(
        baseline_l12_phase,
        retained_maximum_degree=6,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        jacobian_steps=steps,
    )

    assert restricted.source_maximum_degree == 12
    assert restricted.retained_maximum_degree == 6
    assert restricted.retained_mode_count == 3
    for observed, expected in zip(
        restricted.whitened_responses,
        full.whitened_responses,
    ):
        assert observed == pytest.approx(expected[:3, :3], abs=2e-10)
    assert restricted.response_norm_upper_bound < 1.0
    assert restricted.finite_block_closed
    assert not restricted.finite_low_block_certified


@pytest.mark.parametrize(
    ("retained", "error"),
    ((5, ValueError), (14, ValueError), (True, TypeError)),
)
def test_restricted_low_block_rejects_invalid_cutoffs(
    baseline_l12_phase,
    retained,
    error,
):
    with pytest.raises(error):
        evaluate_chapter5_wlc_restricted_susceptibility_block(
            baseline_l12_phase,
            retained_maximum_degree=retained,
            beta_stacking_energy=0.0,
            angular_excluded_scale=1.0,
            maier_saupe_strength=0.0,
        )


def test_restricted_low_block_arrays_are_read_only(baseline_l12_phase):
    result = evaluate_chapter5_wlc_restricted_susceptibility_block(
        baseline_l12_phase,
        retained_maximum_degree=4,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
    )

    assert not result.interaction_weights.flags.writeable
    assert all(not matrix.flags.writeable for matrix in result.whitened_responses)
