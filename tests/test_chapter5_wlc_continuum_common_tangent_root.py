from chromonic.chapter5_wlc_continuum_common_tangent_root import (
    certify_chapter5_wlc_continuum_common_tangent_branch_tube,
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


def test_continuum_common_tangent_branch_tube_preserves_predictor_cancellation():
    result = certify_chapter5_wlc_continuum_common_tangent_branch_tube(
        center_densities=(1.5, 2.0),
        log_persistence_tangent=(-0.4, -0.2),
        log_persistence_half_width=1e-3,
        remainder_radii=(0.02, 0.02),
        point_residual_lower=(-1e-5, -1e-5),
        point_residual_upper=(1e-5, 1e-5),
        jacobian_lower=((-2.01, 0.49), (-1.01, -1e-4)),
        jacobian_upper=((-1.99, 0.51), (-0.99, 1e-4)),
        log_persistence_residual_derivative_lower=(-0.71, -0.41),
        log_persistence_residual_derivative_upper=(-0.69, -0.39),
        center_inverse=((0.0, -1.0), (2.0, -4.0)),
        tail_gap_lower=0.2,
        continuum_parameter_value_transfer=True,
        continuum_parameter_derivative_transfer=True,
    )

    assert result.closed
    assert result.certified_uniform_unique
    assert result.krawczyk.certified_unique
    assert result.predictor_residual_interval[0][0] < 0.0


def test_continuum_common_tangent_branch_tube_fails_closed_without_parameter_tail():
    result = certify_chapter5_wlc_continuum_common_tangent_branch_tube(
        center_densities=(1.5, 2.0),
        log_persistence_tangent=(-0.4, -0.2),
        log_persistence_half_width=1e-3,
        remainder_radii=(0.02, 0.02),
        point_residual_lower=(-1e-5, -1e-5),
        point_residual_upper=(1e-5, 1e-5),
        jacobian_lower=((-2.01, 0.49), (-1.01, -1e-4)),
        jacobian_upper=((-1.99, 0.51), (-0.99, 1e-4)),
        log_persistence_residual_derivative_lower=(-0.71, -0.41),
        log_persistence_residual_derivative_upper=(-0.69, -0.39),
        center_inverse=((0.0, -1.0), (2.0, -4.0)),
        tail_gap_lower=0.2,
        continuum_parameter_value_transfer=True,
        continuum_parameter_derivative_transfer=False,
    )

    assert not result.closed
    assert not result.certified_uniform_unique
    assert result.status == "chapter5_wlc_continuum_branch_tube_open"


def test_continuum_branch_tube_accepts_a_correlated_predictor_derivative():
    result = certify_chapter5_wlc_continuum_common_tangent_branch_tube(
        center_densities=(1.5, 2.0),
        log_persistence_tangent=(-0.4, -0.2),
        log_persistence_half_width=1e-3,
        remainder_radii=(0.02, 0.02),
        point_residual_lower=(-1e-5, -1e-5),
        point_residual_upper=(1e-5, 1e-5),
        jacobian_lower=((-2.01, 0.4), (-1.05, -0.05)),
        jacobian_upper=((-1.99, 0.6), (-0.95, 0.05)),
        log_persistence_residual_derivative_lower=(-0.9, -0.6),
        log_persistence_residual_derivative_upper=(-0.5, -0.2),
        predictor_residual_derivative_lower=(-1e-3, -1e-3),
        predictor_residual_derivative_upper=(1e-3, 1e-3),
        center_inverse=((0.0, -1.0), (2.0, -4.0)),
        tail_gap_lower=0.2,
        continuum_parameter_value_transfer=True,
        continuum_parameter_derivative_transfer=True,
    )

    assert result.closed
    assert result.correlated_predictor_derivative_enclosed
    assert result.predictor_residual_derivative_interval == (
        (-1e-3, 1e-3),
        (-1e-3, 1e-3),
    )
