from chromonic.chapter5_wlc_continuum_common_tangent_root import (
    certify_chapter5_wlc_continuum_common_tangent_root,
)


def test_common_tangent_krawczyk_closes_a_synthetic_root():
    result = certify_chapter5_wlc_continuum_common_tangent_root(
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

    assert result.closed
    assert result.krawczyk.certified_unique
    assert result.joint_interval_newton
    assert result.continuous_coexistence_root_certified


def test_common_tangent_krawczyk_fails_closed_for_a_broad_residual():
    result = certify_chapter5_wlc_continuum_common_tangent_root(
        center_densities=(1.5, 2.0),
        density_radii=(1e-3, 1e-3),
        center_residual_lower=(-0.1, -0.1),
        center_residual_upper=(0.1, 0.1),
        isotropic_multiplier_derivative_interval=(-2.01, -1.99),
        nematic_multiplier_derivative_interval=(-0.51, -0.49),
        tail_gap_lower=0.2,
        thermodynamic_value_transfer=True,
        thermodynamic_derivative_transfer=True,
    )

    assert not result.closed
    assert not result.krawczyk.certified_unique
    assert not result.joint_interval_newton
    assert not result.continuous_coexistence_root_certified


def test_common_tangent_krawczyk_rejects_unproved_transfer():
    result = certify_chapter5_wlc_continuum_common_tangent_root(
        center_densities=(1.5, 2.0),
        density_radii=(0.02, 0.02),
        center_residual_lower=(-1e-4, -1e-4),
        center_residual_upper=(1e-4, 1e-4),
        isotropic_multiplier_derivative_interval=(-2.01, -1.99),
        nematic_multiplier_derivative_interval=(-0.51, -0.49),
        tail_gap_lower=0.2,
        thermodynamic_value_transfer=False,
        thermodynamic_derivative_transfer=True,
    )

    assert not result.closed
    assert not result.joint_interval_newton
    assert result.status == "chapter5_wlc_continuum_common_tangent_root_open"
