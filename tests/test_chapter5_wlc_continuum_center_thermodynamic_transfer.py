import numpy as np

from chromonic.chapter5_wlc_arb_reduced_thermodynamic_center import (
    Chapter5WLCArbReducedThermodynamicCenter,
)
from chromonic.chapter5_wlc_continuum_center_thermodynamic_transfer import (
    certify_chapter5_wlc_continuum_center_thermodynamic_transfer,
)


def _center():
    return Chapter5WLCArbReducedThermodynamicCenter(
        maximum_degree=20,
        angular_dimension=11,
        precision_bits=160,
        lambda_domain_interval=(0.99, 1.01),
        lambda_newton_interval=(0.999, 1.001),
        mass_at_seed_interval=(1.99, 2.01),
        mass_at_newton_interval=(2.0, 2.0),
        aggregate_density_interval=(0.7, 0.71),
        multiplier_residual_interval=(-1e-8, 1e-8),
        pressure_residual_interval=(-2e-8, 2e-8),
        common_tangent_residual_interval=(-3e-9, 3e-9),
        generator_field_consistent=True,
        fixed_mass_lambda_enclosed=True,
        mass_constraint_enclosed=True,
        reduced_free_energy_identity_applied=True,
        finite_angular_center_enclosed=True,
        status="chapter5_wlc_arb_reduced_thermodynamic_center_enclosed",
    )


def test_center_thermodynamic_transfer_keeps_joint_residual_small():
    result = certify_chapter5_wlc_continuum_center_thermodynamic_transfer(
        finite_center=_center(),
        molecular_density=2.0,
        p20_source_low=np.asarray([1.0]),
        p20_source_high=np.asarray([0.1]),
        finite_source_low=np.asarray([1.0 + 1e-8]),
        finite_source_high=np.asarray([0.1 - 1e-8]),
        exact_source_to_p20_low_upper=2e-7,
        exact_source_to_p20_high_upper=3e-7,
        density_offset=2e-8,
        stationary_source_density_derivative_low_upper=4.0,
        stationary_source_density_derivative_high_upper=1.0,
        low_multiplier_gradient_upper=1.2,
        high_multiplier_gradient_upper=0.03,
        response_operator_norm_upper=0.8,
    )

    assert result.closed
    assert result.multiplier_residual_interval[0] < 0.0
    assert result.multiplier_residual_interval[1] > 0.0
    assert result.common_tangent_residual_interval[0] < 0.0
    assert result.common_tangent_residual_interval[1] > 0.0
    assert result.thermodynamic_value_transfer
    assert not result.joint_interval_newton
