import numpy as np

from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_center_semigroup,
    certify_chapter5_wlc_p20_h4_center_remote_tail,
)
from chromonic.chapter5_wlc_p20_relative_tail import (
    evaluate_chapter5_wlc_p20_h4_tail_target,
)
from chromonic.chapter5_wlc_spectral_represented_tail import (
    certify_chapter5_wlc_complete_center_residual,
    certify_chapter5_wlc_spectral_represented_tail,
)
from scripts.check_chapter5_wlc_continuum_coexistence_bridge import (
    BASELINE_L10_P20_CENTER,
)


def _baseline_inputs():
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
        spectral_component_count=10,
    )
    remote = certify_chapter5_wlc_p20_h4_center_remote_tail(
        target=target,
        semigroup=semigroup,
    )
    return center, semigroup, remote


def test_six_mode_spectral_remainder_closes_exact_represented_tail() -> None:
    center, semigroup, remote = _baseline_inputs()

    result = certify_chapter5_wlc_spectral_represented_tail(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        molecular_density=float(center[1]),
        retained_maximum_degree=20,
        represented_maximum_degree=400,
        semigroup=semigroup,
        remote_tail=remote,
        required_high_residual_upper=6.95015820249124e-7,
        precision_bits=128,
    )

    assert result.leading_component_count == 10
    assert result.source_projection_remainder_upper < 1e-12
    assert result.remainder_spectral_gap_lower > 8.0
    assert result.leading_trial_energy_upper < 6e-8
    assert result.leading_kernel_correction_energy_upper < 1e-9
    assert result.spectral_remainder_energy_upper < 3e-8
    assert result.exact_represented_energy_upper < 9e-8
    assert (
        result.complete_center_high_residual_upper
        < result.required_high_residual_upper
    )
    assert result.infinite_represented_tail_enclosed
    assert result.center_high_residual_sufficient
    assert not result.source_rectangle_transferred
    assert not result.joint_interval_newton
    assert not result.continuous_coexistence_root_certified
    assert result.closed


def test_complete_center_residual_fits_two_block_multiplier_target() -> None:
    center, semigroup, remote = _baseline_inputs()
    spectral = certify_chapter5_wlc_spectral_represented_tail(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        molecular_density=float(center[1]),
        retained_maximum_degree=20,
        represented_maximum_degree=400,
        semigroup=semigroup,
        remote_tail=remote,
        required_high_residual_upper=6.95015820249124e-7,
        precision_bits=128,
    )

    result = certify_chapter5_wlc_complete_center_residual(
        field_coefficients=center[2:12],
        molecular_density=float(center[1]),
        spectral_tail=spectral,
    )

    assert result.low_preconditioned_residual_upper < 5e-8
    assert result.retained_high_residual_upper < 2e-8
    assert (
        result.complete_high_residual_upper
        < result.required_high_residual_upper
    )
    assert result.low_residual_enclosed
    assert result.high_residual_enclosed
    assert result.center_residual_sufficient
    assert not result.source_rectangle_transferred
    assert result.closed
