import numpy as np
from fractions import Fraction

from chromonic.chapter5_wlc_h4_semigroup import (
    _legendre_triple_fraction,
    certify_chapter5_wlc_h4_center_semigroup,
    certify_chapter5_wlc_p20_h4_center_remote_tail,
)
from chromonic.chapter5_wlc_p20_relative_tail import (
    evaluate_chapter5_wlc_p20_h4_tail_target,
)
from scripts.check_chapter5_wlc_continuum_coexistence_bridge import (
    BASELINE_L10_P20_CENTER,
)


def test_exact_legendre_triple_has_the_expected_identity_slice():
    assert _legendre_triple_fraction(0, 8, 8) == Fraction(1, 17)
    assert _legendre_triple_fraction(2, 4, 8) == 0


def test_baseline_h4_center_semigroup_closes_below_the_tail_target():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)

    result = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
    )

    assert result.closed
    assert len(result.field_signature) == 64
    assert result.exact_gaunt_enclosed
    assert result.leading_spectrum_isolated
    assert result.high_energy_tail_enclosed
    assert result.semigroup_h2_prefactor_upper < 40.0
    assert result.semigroup_h2_prefactor_upper < (
        result.semigroup_h4_prefactor_upper
    )
    assert result.semigroup_h4_prefactor_upper < 1328.95589227248
    assert result.semigroup_value_linf_prefactor_upper < 12.0
    assert result.semigroup_gradient_linf_prefactor_upper < 100.0
    assert result.semigroup_laplacian_linf_prefactor_upper < 200.0
    assert (
        2.0 * result.semigroup_value_linf_prefactor_upper
        + 2.0 * result.semigroup_gradient_linf_prefactor_upper
        + result.semigroup_laplacian_linf_prefactor_upper
        < 410.0
    )
    assert result.analytic_component_tail_upper < 10.0
    assert result.remainder_spectral_gap_lower > 8.0
    assert 0.0 < result.source_projection_remainder_upper < 1e-12
    assert all(
        0.0
        <= component.trial_projection_lower
        <= component.trial_projection_upper
        for component in result.components
    )
    assert all(
        component.h2_component_upper <= component.component_upper
        for component in result.components
    )
    assert not result.source_rectangle_transferred
    assert not result.continuous_coexistence_root_certified


def test_semigroup_certificate_fails_closed_when_the_required_budget_is_too_small():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)

    result = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1000.0,
    )

    assert not result.closed
    assert not result.semigroup_h4_envelope_enclosed
    assert result.status == "chapter5_wlc_h4_center_semigroup_not_enclosed"


def test_baseline_semigroup_closes_the_center_remote_energy_tail():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    degrees = np.arange(0, 402, 2, dtype=float)
    modes = np.exp(-0.08 * degrees)
    modes[0] = 1.0
    target = evaluate_chapter5_wlc_p20_h4_tail_target(
        represented_maximum_degree=400,
        normalized_segment_modes=modes,
        molecular_density=float(center[1]),
        angular_excluded_scale=1.0,
        required_energy_residual_upper=6.95015820249124e-7,
        annealed_tail_gap=0.37001503748497644,
        activity_prefactor=1.0,
    )
    semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=(
            target.semigroup_h4_prefactor_ceiling_lower
        ),
    )

    result = certify_chapter5_wlc_p20_h4_center_remote_tail(
        target=target,
        semigroup=semigroup,
    )

    assert result.closed
    assert result.remote_energy_tail_upper < 6.95015820249124e-7
    assert not result.source_rectangle_transferred
    assert not result.joint_interval_newton
