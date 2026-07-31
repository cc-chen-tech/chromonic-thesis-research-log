from dataclasses import replace

import pytest

from chromonic.chapter5_wlc_continuum_common_tangent_root import (
    certify_chapter5_wlc_continuum_common_tangent_root,
)
from chromonic.chapter5_wlc_continuum_persistence_ift import (
    certify_chapter5_wlc_continuum_persistence_ift,
)
from chromonic.chapter5_wlc_source_completion import (
    certify_chapter5_wlc_source_completion,
)


def _source_completion():
    return certify_chapter5_wlc_source_completion(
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


def _root():
    return certify_chapter5_wlc_continuum_common_tangent_root(
        center_densities=(1.5, 2.0),
        density_radii=(0.02, 0.02),
        center_residual_lower=(-1e-4, -1e-4),
        center_residual_upper=(1e-4, 1e-4),
        isotropic_multiplier_derivative_interval=(-2.01, -1.99),
        nematic_multiplier_derivative_interval=(-0.51, -0.49),
        tail_gap_lower=0.2,
        thermodynamic_value_transfer=True,
        thermodynamic_derivative_transfer=True,
    )


def test_continuum_ift_supplies_a_nonzero_but_unquantified_lp_neighborhood():
    result = certify_chapter5_wlc_continuum_persistence_ift(
        baseline_persistence_length=10.0,
        source_completion=_source_completion(),
        common_tangent_root=_root(),
    )

    assert result.closed
    assert result.nonzero_persistence_neighborhood_exists
    assert result.tail_gap_lower == 0.2
    assert not result.quantitative_half_width_certified
    assert not result.continuum_branch_tube_certified


def test_continuum_ift_rejects_an_open_root():
    root = replace(
        _root(),
        continuous_coexistence_root_certified=False,
    )

    with pytest.raises(ValueError, match="common_tangent_root"):
        certify_chapter5_wlc_continuum_persistence_ift(
            baseline_persistence_length=10.0,
            source_completion=_source_completion(),
            common_tangent_root=root,
        )
