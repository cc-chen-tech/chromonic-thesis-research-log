import numpy as np
import pytest

from chromonic.chapter5_wlc_signed_thermodynamic_derivative import (
    certify_chapter5_wlc_signed_thermodynamic_derivative,
)


def test_signed_derivative_certificate_closes_a_nondegenerate_toy_branch():
    result = certify_chapter5_wlc_signed_thermodynamic_derivative(
        center_nematic_density=2.0,
        nematic_density_interval=(1.99, 2.01),
        isotropic_density_interval=(1.49, 1.51),
        center_source_low=np.asarray([-1.0]),
        center_source_high=np.asarray([-0.01]),
        source_low_radius=1e-3,
        source_high_radius=1e-3,
        center_multiplier_gradient_low=np.asarray([-1.0]),
        center_multiplier_gradient_high=np.asarray([-0.01]),
        low_multiplier_gradient_deviation_upper=1e-3,
        high_multiplier_gradient_absolute_upper=0.02,
        center_source_derivative_low=np.asarray([-0.8]),
        center_source_derivative_high=np.asarray([-0.01]),
        center_response_low_low=np.asarray([[0.2]]),
        center_response_low_high_norm=0.01,
        center_response_high_low_norm=0.01,
        center_response_high_high_norm=0.01,
        continuum_low_low_deviation_upper=1e-3,
        continuum_cross_block_upper=0.02,
        continuum_high_block_upper=0.02,
        low_inverse_norm_upper=1.3,
        preconditioned_majorant_matrix=np.asarray(
            [[0.01, 0.03], [0.02, 0.02]]
        ),
        normalized_mass_susceptibility_interval=(4.9, 5.1),
        isotropic_physical_derivative_interval=(-2.1, -1.9),
        constant_field_density_derivative=1.5,
    )

    assert result.closed
    assert (
        result.nematic_physical_derivative_lower
        <= result.nematic_physical_derivative_upper
        < 0.0
    )
    assert result.nematic_physical_derivative_upper < 0.0
    assert result.isotropic_physical_derivative_upper < 0.0
    assert result.reduced_jacobian_determinant_lower > 0.0
    assert result.thermodynamic_derivative_transfer
    assert not result.joint_interval_newton
    assert not result.continuous_coexistence_root_certified


def test_signed_derivative_fails_closed_when_the_upper_bound_crosses_zero():
    result = certify_chapter5_wlc_signed_thermodynamic_derivative(
        center_nematic_density=2.0,
        nematic_density_interval=(1.9, 2.1),
        isotropic_density_interval=(1.4, 1.6),
        center_source_low=np.asarray([-1.0]),
        center_source_high=np.asarray([-0.01]),
        source_low_radius=0.2,
        source_high_radius=0.1,
        center_multiplier_gradient_low=np.asarray([-1.0]),
        center_multiplier_gradient_high=np.asarray([-0.01]),
        low_multiplier_gradient_deviation_upper=0.4,
        high_multiplier_gradient_absolute_upper=0.5,
        center_source_derivative_low=np.asarray([-0.8]),
        center_source_derivative_high=np.asarray([-0.01]),
        center_response_low_low=np.asarray([[0.2]]),
        center_response_low_high_norm=0.01,
        center_response_high_low_norm=0.01,
        center_response_high_high_norm=0.01,
        continuum_low_low_deviation_upper=0.1,
        continuum_cross_block_upper=0.2,
        continuum_high_block_upper=0.2,
        low_inverse_norm_upper=1.3,
        preconditioned_majorant_matrix=np.asarray(
            [[0.1, 0.2], [0.2, 0.1]]
        ),
        normalized_mass_susceptibility_interval=(4.9, 5.1),
        isotropic_physical_derivative_interval=(-2.1, -1.9),
        constant_field_density_derivative=1.5,
    )

    assert not result.closed
    assert not result.thermodynamic_derivative_transfer
    assert result.reduced_jacobian_determinant_lower == 0.0


def test_signed_derivative_rejects_a_noncontractive_majorant():
    with pytest.raises(ValueError, match="positive contraction"):
        certify_chapter5_wlc_signed_thermodynamic_derivative(
            center_nematic_density=2.0,
            nematic_density_interval=(1.99, 2.01),
            isotropic_density_interval=(1.49, 1.51),
            center_source_low=np.asarray([-1.0]),
            center_source_high=np.asarray([-0.01]),
            source_low_radius=1e-3,
            source_high_radius=1e-3,
            center_multiplier_gradient_low=np.asarray([-1.0]),
            center_multiplier_gradient_high=np.asarray([-0.01]),
            low_multiplier_gradient_deviation_upper=1e-3,
            high_multiplier_gradient_absolute_upper=0.02,
            center_source_derivative_low=np.asarray([-0.8]),
            center_source_derivative_high=np.asarray([-0.01]),
            center_response_low_low=np.asarray([[0.2]]),
            center_response_low_high_norm=0.01,
            center_response_high_low_norm=0.01,
            center_response_high_high_norm=0.01,
            continuum_low_low_deviation_upper=1e-3,
            continuum_cross_block_upper=0.02,
            continuum_high_block_upper=0.02,
            low_inverse_norm_upper=1.3,
            preconditioned_majorant_matrix=np.asarray(
                [[0.9, 0.9], [0.9, 0.9]]
            ),
            normalized_mass_susceptibility_interval=(4.9, 5.1),
            isotropic_physical_derivative_interval=(-2.1, -1.9),
            constant_field_density_derivative=1.5,
        )
