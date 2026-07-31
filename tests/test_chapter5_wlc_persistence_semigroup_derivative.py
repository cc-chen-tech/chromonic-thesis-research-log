import numpy as np

from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_center_semigroup,
)
from chromonic.chapter5_wlc_persistence_semigroup_derivative import (
    certify_chapter5_wlc_center_persistence_semigroup_derivative,
)
from scripts.check_chapter5_wlc_arb_local_root import (
    BASELINE_L10_LOG_PERSISTENCE_TANGENT,
    BASELINE_L10_P20_CENTER,
)


def test_center_persistence_tail_reports_the_sharp_multiplier_gap():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    tangent = np.asarray(BASELINE_L10_LOG_PERSISTENCE_TANGENT, dtype=float)
    semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
    )
    derivative_expansion = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
        spectral_component_count=10,
    )

    result = certify_chapter5_wlc_center_persistence_semigroup_derivative(
        field_coefficients=center[2:12],
        field_log_persistence_tangent=tangent[2:12],
        lambda_log_persistence_tangent=float(tangent[-1]),
        nematic_density_log_persistence_tangent=float(tangent[1]),
        persistence_length=10.0,
        molecular_density=float(center[1]),
        represented_maximum_degree=400,
        log_persistence_half_width=1e-5,
        semigroup=semigroup,
        derivative_spectral_expansion=derivative_expansion,
        required_remote_energy_derivative_upper=0.005,
        precision_bits=128,
    )

    assert result.exact_leading_direction_enclosed
    assert result.derivative_spectral_component_count == 10
    assert result.derivative_remainder_gap_lower > 20.0
    assert result.first_unretained_degree == 22
    assert 20.0 < result.unretained_energy_derivative_upper < 30.0
    assert (
        result.unretained_energy_derivative_upper
        * result.log_persistence_half_width
        < 3e-4
    )
    assert result.spectral_h2_multiplier_norm_upper > 60.0
    assert result.leading_leading_h2_prefactor_upper < 100.0
    assert result.projected_output_remainder_h2_prefactor_upper < 0.02
    assert result.output_remainder_h2_prefactor_upper < 0.1
    assert result.double_remainder_h2_prefactor_upper < 1e-6
    assert 0.0 < result.remote_energy_derivative_upper < 0.005
    assert result.center_parameter_derivative_transfer
    assert result.closed
    assert not result.source_rectangle_transferred
    assert not result.continuum_branch_tube_certified


def test_center_persistence_tail_rejects_an_incompatible_expansion():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    tangent = np.asarray(BASELINE_L10_LOG_PERSISTENCE_TANGENT, dtype=float)
    semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
    )
    incompatible = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=11.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
        spectral_component_count=10,
    )

    with np.testing.assert_raises_regex(ValueError, "same center operator"):
        certify_chapter5_wlc_center_persistence_semigroup_derivative(
            field_coefficients=center[2:12],
            field_log_persistence_tangent=tangent[2:12],
            lambda_log_persistence_tangent=float(tangent[-1]),
            nematic_density_log_persistence_tangent=float(tangent[1]),
            persistence_length=10.0,
            molecular_density=float(center[1]),
            represented_maximum_degree=400,
            log_persistence_half_width=1e-5,
            semigroup=semigroup,
            derivative_spectral_expansion=incompatible,
            required_remote_energy_derivative_upper=0.005,
            precision_bits=128,
        )


def test_center_persistence_tail_rejects_a_different_field_expansion():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    tangent = np.asarray(BASELINE_L10_LOG_PERSISTENCE_TANGENT, dtype=float)
    semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
    )
    changed = center[2:12].copy()
    changed[-1] = np.nextafter(changed[-1], np.inf)
    incompatible = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=changed,
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
        spectral_component_count=10,
    )

    with np.testing.assert_raises_regex(ValueError, "same center operator"):
        certify_chapter5_wlc_center_persistence_semigroup_derivative(
            field_coefficients=center[2:12],
            field_log_persistence_tangent=tangent[2:12],
            lambda_log_persistence_tangent=float(tangent[-1]),
            nematic_density_log_persistence_tangent=float(tangent[1]),
            persistence_length=10.0,
            molecular_density=float(center[1]),
            represented_maximum_degree=400,
            log_persistence_half_width=1e-5,
            semigroup=semigroup,
            derivative_spectral_expansion=incompatible,
            required_remote_energy_derivative_upper=0.005,
            precision_bits=128,
        )


def test_six_component_source_theorem_alone_closes_with_a_looser_bound():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    tangent = np.asarray(BASELINE_L10_LOG_PERSISTENCE_TANGENT, dtype=float)
    semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
    )

    result = certify_chapter5_wlc_center_persistence_semigroup_derivative(
        field_coefficients=center[2:12],
        field_log_persistence_tangent=tangent[2:12],
        lambda_log_persistence_tangent=float(tangent[-1]),
        nematic_density_log_persistence_tangent=float(tangent[1]),
        persistence_length=10.0,
        molecular_density=float(center[1]),
        represented_maximum_degree=400,
        log_persistence_half_width=1e-5,
        semigroup=semigroup,
        required_remote_energy_derivative_upper=0.005,
        precision_bits=128,
    )

    assert result.derivative_spectral_component_count == 6
    assert result.first_unretained_degree == 22
    assert result.remote_energy_derivative_upper < 0.005
    assert result.remote_energy_derivative_upper > 0.001
    assert result.center_parameter_derivative_transfer
    assert result.closed
