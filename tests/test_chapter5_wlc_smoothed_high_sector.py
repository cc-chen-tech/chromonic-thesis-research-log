import math

import pytest

from chromonic.chapter5_wlc_smoothed_high_sector import (
    evaluate_chapter5_wlc_finite_response_sobolev_diagnostic,
    evaluate_chapter5_wlc_smoothed_high_sector,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)
from scripts.check_chapter5_wlc_source_sobolev import _solve_refined_root
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


def test_smoothed_high_sector_uses_first_omitted_mode():
    result = evaluate_chapter5_wlc_smoothed_high_sector(
        retained_maximum_degree=8,
        molecular_density=2.36551,
        angular_excluded_scale=1.0,
        response_sobolev_bound=40.0,
        response_sobolev_certified=True,
    )
    degree = 10
    expected_ratio = (
        2.0
        * 2.36551
        * -chapter6_onsager_even_eigenvalue_closed_form(degree)
        / (degree * (degree + 1.0))
    )

    assert result.first_high_degree == degree
    assert result.interaction_hminus1_ratio == pytest.approx(expected_ratio)
    assert result.smoothed_high_sector_bound == pytest.approx(
        40.0 * expected_ratio
    )
    assert result.inverse_fifth_scaled_ratio == pytest.approx(
        expected_ratio * degree**5
    )
    assert result.onsager_recurrence_monotone
    assert result.sobolev_response_certified
    assert result.production_gate_passed
    assert result.closed


def test_smoothed_high_sector_decreases_at_inverse_fifth_rate():
    results = [
        evaluate_chapter5_wlc_smoothed_high_sector(
            retained_maximum_degree=degree,
            molecular_density=2.36551,
            angular_excluded_scale=1.0,
            response_sobolev_bound=40.0,
            response_sobolev_certified=True,
        )
        for degree in (8, 20, 40)
    ]

    assert (
        results[0].smoothed_high_sector_bound
        > results[1].smoothed_high_sector_bound
        > results[2].smoothed_high_sector_bound
        > 0.0
    )
    scaled = [row.inverse_fifth_scaled_ratio for row in results]
    assert max(scaled) / min(scaled) < 1.4


def test_smoothed_high_sector_fails_closed_for_uncertified_response_constant():
    result = evaluate_chapter5_wlc_smoothed_high_sector(
        retained_maximum_degree=40,
        molecular_density=2.36551,
        angular_excluded_scale=1.0,
        response_sobolev_bound=1e-6,
        response_sobolev_certified=False,
    )

    assert result.numerical_gate_passed
    assert not result.sobolev_response_certified
    assert not result.production_gate_passed
    assert not result.closed
    assert result.status == "chapter5_wlc_smoothed_high_sector_open"


def test_smoothed_high_sector_reports_required_sobolev_constant():
    result = evaluate_chapter5_wlc_smoothed_high_sector(
        retained_maximum_degree=8,
        molecular_density=2.36551,
        angular_excluded_scale=1.0,
        response_sobolev_bound=10000.0,
        response_sobolev_certified=True,
        contraction_threshold=0.25,
    )

    assert result.maximum_admissible_response_sobolev_bound == pytest.approx(
        0.25 / result.interaction_hminus1_ratio
    )
    assert not result.numerical_gate_passed
    assert not result.production_gate_passed
    assert not result.closed


@pytest.mark.parametrize(
    ("name", "value", "error"),
    (
        ("retained_maximum_degree", 3, ValueError),
        ("molecular_density", 0.0, ValueError),
        ("angular_excluded_scale", math.inf, ValueError),
        ("response_sobolev_bound", True, TypeError),
        ("response_sobolev_certified", 1, TypeError),
        ("contraction_threshold", -1.0, ValueError),
    ),
)
def test_smoothed_high_sector_rejects_invalid_inputs(name, value, error):
    arguments = dict(
        retained_maximum_degree=8,
        molecular_density=2.36551,
        angular_excluded_scale=1.0,
        response_sobolev_bound=40.0,
        response_sobolev_certified=True,
        contraction_threshold=1.0,
    )
    arguments[name] = value

    with pytest.raises(error):
        evaluate_chapter5_wlc_smoothed_high_sector(**arguments)


def test_finite_response_sobolev_diagnostic_reconstructs_l12_center():
    phase = _solve_refined_root(12, None).result.nematic
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        phase,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
    )

    result = evaluate_chapter5_wlc_finite_response_sobolev_diagnostic(block)

    assert result.maximum_degree == 12
    assert result.maximum_weighted_response_eigenvalue == pytest.approx(
        305.4400662089614,
        rel=2e-10,
    )
    assert result.finite_upper_bound == pytest.approx(
        305.44006668646364,
        rel=2e-10,
    )
    assert result.step_spread_allowance < 1e-3
    assert result.finite_diagnostic_closed
    assert not result.continuum_response_sobolev_certified
    assert result.status == (
        "chapter5_wlc_finite_response_sobolev_diagnostic_closed"
    )


def test_finite_response_sobolev_diagnostic_rejects_wrong_type():
    with pytest.raises(TypeError):
        evaluate_chapter5_wlc_finite_response_sobolev_diagnostic(object())
