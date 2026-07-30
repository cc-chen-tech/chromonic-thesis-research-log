import numpy as np
import pytest

from chromonic.chapter5_wlc_preconditioned_source import (
    certify_chapter5_wlc_preconditioned_source,
)


def _closed_arguments():
    return dict(
        center_low_response_bound=0.5755273180532774,
        low_response_variation_bound=0.006,
        high_response_on_ball=0.2596857821949207,
        low_residual_bound=0.0,
        high_residual_bound=0.0011068426335804976,
        proposed_low_radius=0.0030,
        proposed_high_radius=0.0032,
        certified_working_radius=0.0068349292663705714,
        center_low_block_certified=True,
        low_variation_certified=True,
        high_block_certified=True,
        residual_certified=True,
        positive_block_structure_certified=True,
    )


def test_preconditioned_two_block_radii_certificate_closes():
    result = certify_chapter5_wlc_preconditioned_source(**_closed_arguments())

    assert result.low_inverse_norm_bound == pytest.approx(
        1.0 / (1.0 - 0.5755273180532774)
    )
    assert result.cross_block_bound == pytest.approx(
        np.sqrt((0.5755273180532774 + 0.006) * 0.2596857821949207)
    )
    assert result.majorant_matrix.shape == (2, 2)
    assert result.majorant_spectral_radius < 1.0
    assert np.all(result.invariance_slacks > 0.0)
    assert result.weighted_contraction_bound < 1.0
    assert result.directed_rounding_closed
    assert result.rectangle_inside_certified_ball
    assert result.source_enclosed
    assert result.locally_unique
    assert result.status == "chapter5_wlc_preconditioned_source_certified"


def test_preconditioned_source_fails_closed_without_one_input_certificate():
    arguments = _closed_arguments()
    arguments["low_variation_certified"] = False
    result = certify_chapter5_wlc_preconditioned_source(**arguments)

    assert result.algebraic_radii_closed
    assert not result.source_enclosed
    assert not result.locally_unique
    assert result.status == "chapter5_wlc_preconditioned_source_open"


def test_preconditioned_source_reports_noninvariant_rectangle():
    arguments = _closed_arguments()
    arguments["proposed_low_radius"] = 0.001
    arguments["proposed_high_radius"] = 0.001
    result = certify_chapter5_wlc_preconditioned_source(**arguments)

    assert np.any(result.invariance_slacks <= 0.0)
    assert not result.algebraic_radii_closed
    assert not result.source_enclosed


@pytest.mark.parametrize(
    ("replacement", "error"),
    (
        ({"center_low_response_bound": 1.0}, ValueError),
        ({"low_response_variation_bound": -0.1}, ValueError),
        ({"proposed_high_radius": 0.0}, ValueError),
        ({"certified_working_radius": 0.0}, ValueError),
        ({"residual_certified": 1}, TypeError),
    ),
)
def test_preconditioned_source_rejects_invalid_controls(replacement, error):
    arguments = _closed_arguments()
    arguments.update(replacement)
    with pytest.raises(error):
        certify_chapter5_wlc_preconditioned_source(**arguments)


def test_preconditioned_source_rejects_rectangle_outside_certified_ball():
    arguments = _closed_arguments()
    arguments["certified_working_radius"] = 0.004
    result = certify_chapter5_wlc_preconditioned_source(**arguments)

    assert not result.rectangle_inside_certified_ball
    assert not result.algebraic_radii_closed
    assert not result.source_enclosed


def test_l400_retained_p100_trial_closes_only_the_algebraic_target():
    result = certify_chapter5_wlc_preconditioned_source(
        center_low_response_bound=0.5755273180532774,
        low_response_variation_bound=0.09649177431506893,
        high_response_on_ball=0.07145226978107604,
        low_residual_bound=0.0,
        high_residual_bound=0.0011068426335804976,
        proposed_low_radius=0.001145,
        proposed_high_radius=0.001570,
        certified_working_radius=0.004 / 1.9276254511878403,
        center_low_block_certified=False,
        low_variation_certified=False,
        high_block_certified=True,
        residual_certified=True,
        positive_block_structure_certified=True,
    )

    assert result.weighted_contraction_bound == pytest.approx(
        0.9351747849558965
    )
    assert result.invariance_slacks == pytest.approx(
        (7.42248712e-5, 1.00075197e-4),
        rel=2e-8,
    )
    assert result.algebraic_radii_closed
    assert not result.low_variation_certified
    assert not result.center_low_block_certified
    assert not result.source_enclosed
