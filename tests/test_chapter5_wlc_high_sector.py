import pytest
from fractions import Fraction

from scripts.check_chapter5_wlc_source_sobolev import _solve_refined_root
from chromonic.chapter5_wlc_high_sector import (
    evaluate_chapter5_wlc_high_sector_response,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)


@pytest.fixture(scope="module")
def baseline_occupation():
    seed = _solve_refined_root(12, None).result.nematic
    phase = _solve_refined_root(
        40,
        seed.result.state.field_coefficients,
    ).result.nematic
    return evaluate_chapter6_continuum_occupation_bound(
        phase,
        field_error_bound=0.0,
        angular_excluded_scale=1.0,
        barta_grid_points=5001,
    )


def test_high_sector_rescaling_matches_source_cutoff(baseline_occupation):
    result = evaluate_chapter5_wlc_high_sector_response(
        baseline_occupation,
        retained_maximum_degree=40,
    )

    assert result.response_bound == pytest.approx(
        baseline_occupation.contraction_ratio,
        rel=2e-14,
    )
    assert result.reference_transfer_enclosed
    assert result.high_sector_bound_closed


def test_high_sector_bound_decreases_with_retained_cutoff(baseline_occupation):
    values = [
        evaluate_chapter5_wlc_high_sector_response(
            baseline_occupation,
            retained_maximum_degree=degree,
        ).response_bound
        for degree in (4, 20, 40)
    ]

    assert values[0] > values[1] > values[2] > 0.0


def test_high_sector_onsager_rescaling_uses_exact_recurrence(
    baseline_occupation,
):
    result = evaluate_chapter5_wlc_high_sector_response(
        baseline_occupation,
        retained_maximum_degree=38,
    )
    expected = Fraction(4 * 21 * 22, 4 * 20 * 20 - 1)

    assert result.onsager_rescaling_exact_numerator == expected.numerator
    assert result.onsager_rescaling_exact_denominator == expected.denominator
    assert result.onsager_rescaling_upper >= float(expected)


@pytest.mark.parametrize("degree", (3, 42))
def test_high_sector_rejects_invalid_retained_cutoff(
    baseline_occupation,
    degree,
):
    with pytest.raises(ValueError, match="retained_maximum_degree"):
        evaluate_chapter5_wlc_high_sector_response(
            baseline_occupation,
            retained_maximum_degree=degree,
        )
