import pytest

from chromonic.chapter5_wlc_source_completion import (
    certify_chapter5_wlc_source_completion,
)


def _arguments():
    return dict(
        center_low_response_bound=0.5755273180532774,
        high_response_on_ball=0.07145226978107604,
        low_residual_bound=6.4e-12,
        high_residual_bound=0.0011068426335804976,
        low_radius=0.0010,
        high_radius=0.00145,
        certified_working_radius=0.004 / 1.9276254511878403,
        low_cubic_response_bound=2.15062450208,
        high_cubic_response_bound=20.0,
        low_quartic_response_bound=39957.8916935803,
        one_high_quartic_response_bound=2105.5,
        two_high_quartic_response_bound=867.0,
        center_low_block_certified=True,
        high_block_certified=True,
        residual_certified=True,
        low_cubic_certified=True,
        high_cubic_certified=True,
        low_quartic_certified=True,
        one_high_quartic_certified=True,
        two_high_quartic_certified=True,
        positive_block_structure_certified=True,
    )


def test_source_completion_composes_anisotropic_taylor_and_radii_bounds():
    result = certify_chapter5_wlc_source_completion(**_arguments())

    expected_low = (
        2.15062450208 * 0.0010
        + 0.5 * 39957.8916935803 * 0.0010**2
    )
    expected_mixed = (
        20.0 * 0.00145
        + 2105.5 * 0.0010 * 0.00145
        + 0.5 * 867.0 * 0.00145**2
    )
    assert result.low_mode_variation_bound == pytest.approx(expected_low)
    assert result.high_induced_variation_bound == pytest.approx(expected_mixed)
    assert result.total_low_block_variation_bound == pytest.approx(
        expected_low + expected_mixed
    )
    assert result.rectangle_inside_certified_ball
    assert result.algebraic_radii_closed
    assert result.source_enclosed
    assert result.locally_unique
    assert result.radii_certificate.low_residual_bound == pytest.approx(6.4e-12)


def test_source_completion_fails_closed_when_two_high_quartic_is_diagnostic():
    arguments = _arguments()
    arguments["two_high_quartic_certified"] = False

    result = certify_chapter5_wlc_source_completion(**arguments)

    assert result.algebraic_radii_closed
    assert not result.source_enclosed
    assert not result.locally_unique
    assert result.status == "chapter5_wlc_source_completion_open"


def test_source_completion_rejects_radius_outside_tensor_domain():
    arguments = _arguments()
    arguments["tensor_domain_low_radius"] = 0.0009

    with pytest.raises(ValueError, match="low_radius exceeds"):
        certify_chapter5_wlc_source_completion(**arguments)


def test_source_completion_reports_open_radii_budget():
    arguments = _arguments()
    arguments["high_cubic_response_bound"] = 200.0

    result = certify_chapter5_wlc_source_completion(**arguments)

    assert not result.algebraic_radii_closed
    assert not result.source_enclosed


def test_source_completion_separates_variation_domain_from_root_radii():
    arguments = _arguments()
    arguments.update(
        tensor_domain_low_radius=0.0013,
        tensor_domain_high_radius=0.0016,
        variation_low_radius=0.0012,
        variation_high_radius=0.0015,
    )

    result = certify_chapter5_wlc_source_completion(**arguments)

    expected_low = (
        2.15062450208 * 0.0012
        + 0.5 * 39957.8916935803 * 0.0012**2
    )
    expected_high = (
        20.0 * 0.0015
        + 2105.5 * 0.0012 * 0.0015
        + 0.5 * 867.0 * 0.0015**2
    )
    assert result.variation_low_radius == 0.0012
    assert result.variation_high_radius == 0.0015
    assert result.low_mode_variation_bound == pytest.approx(expected_low)
    assert result.high_induced_variation_bound == pytest.approx(expected_high)
    assert result.radii_certificate.proposed_low_radius == 0.0010
    assert result.radii_certificate.proposed_high_radius == 0.00145
