import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_arb_affine_thermodynamic_predictor import (
    _half_range_legendre_triple_wigner,
    evaluate_chapter5_wlc_arb_center_mass_enclosure,
    evaluate_chapter5_wlc_arb_affine_thermodynamic_predictor,
)
from chromonic.chapter5_wlc_arb_coexistence import (
    _half_range_legendre_triple,
)


def test_wigner_factorial_triple_matches_polynomial_integral():
    for first, second, third in (
        (0, 0, 0),
        (0, 4, 4),
        (2, 2, 2),
        (2, 4, 6),
        (4, 8, 10),
        (4, 4, 10),
    ):
        assert _half_range_legendre_triple_wigner(
            first,
            second,
            third,
        ) == _half_range_legendre_triple(first, second, third)


def test_arb_affine_predictor_encloses_a_correlated_small_model_direction():
    basis = even_legendre_wlc_basis(4, 64)
    field = np.asarray([-0.4, -0.03])
    generator = np.diag(
        -basis.degrees * (basis.degrees + 1) / 20.0
    )
    generator -= np.einsum(
        "i,ijk->jk",
        field,
        basis.gaunt_tensors[1:],
    )
    assert np.allclose(generator[0, 1:], -field, atol=1e-13)
    center_mass = evaluate_chapter5_wlc_arb_center_mass_enclosure(
        field_coefficients=field,
        nematic_density=2.3,
        lambda_effective=1.4,
        persistence_length=10.0,
        maximum_degree=4,
        retained_field_maximum_degree=4,
        precision_bits=128,
    )
    assert center_mass.closed

    result = evaluate_chapter5_wlc_arb_affine_thermodynamic_predictor(
        field_coefficients=field,
        field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
        isotropic_density=1.9,
        nematic_density=2.3,
        lambda_effective=1.4,
        isotropic_density_log_persistence_tangent=-0.5,
        nematic_density_log_persistence_tangent=-0.3,
        lambda_log_persistence_tangent=0.35,
        persistence_length=10.0,
        log_persistence_half_width=1e-6,
        maximum_degree=4,
        retained_field_maximum_degree=4,
        baseline_tail_gap_lower=0.2,
        precision_bits=128,
        center_mass_enclosure=center_mass,
        lambda_remainder_radius=1e-4,
    )

    assert result.closed
    assert result.affine_direction_correlated
    assert result.center_mass_residual_enclosed
    assert result.finite_tail_gap_lower > 0.0
    assert result.multiplier_predictor_derivative_interval[0] <= (
        result.multiplier_predictor_derivative_interval[1]
    )
    assert not result.continuum_parameter_derivative_transfer


def test_arb_affine_predictor_reconstructs_its_center_mass_enclosure():
    result = evaluate_chapter5_wlc_arb_affine_thermodynamic_predictor(
        field_coefficients=np.asarray([-0.4, -0.03]),
        field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
        isotropic_density=1.9,
        nematic_density=2.3,
        lambda_effective=1.4,
        isotropic_density_log_persistence_tangent=-0.5,
        nematic_density_log_persistence_tangent=-0.3,
        lambda_log_persistence_tangent=0.35,
        persistence_length=10.0,
        log_persistence_half_width=1e-6,
        maximum_degree=4,
        retained_field_maximum_degree=4,
        baseline_tail_gap_lower=0.2,
        precision_bits=128,
        lambda_remainder_radius=1e-4,
    )

    assert result.center_mass_residual_enclosed
    assert result.mass_predictor_residual_interval[0] <= (
        result.mass_predictor_residual_interval[1]
    )


def test_arb_affine_predictor_rejects_a_center_from_another_field():
    center_mass = evaluate_chapter5_wlc_arb_center_mass_enclosure(
        field_coefficients=np.asarray([-0.4, -0.03]),
        nematic_density=2.3,
        lambda_effective=1.4,
        persistence_length=10.0,
        maximum_degree=4,
        retained_field_maximum_degree=4,
        precision_bits=128,
    )

    with pytest.raises(ValueError, match="does not match the field"):
        evaluate_chapter5_wlc_arb_affine_thermodynamic_predictor(
            field_coefficients=np.asarray([-0.41, -0.03]),
            field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
            isotropic_density=1.9,
            nematic_density=2.3,
            lambda_effective=1.4,
            isotropic_density_log_persistence_tangent=-0.5,
            nematic_density_log_persistence_tangent=-0.3,
            lambda_log_persistence_tangent=0.35,
            persistence_length=10.0,
            log_persistence_half_width=1e-6,
            maximum_degree=4,
            retained_field_maximum_degree=4,
            baseline_tail_gap_lower=0.2,
            precision_bits=128,
            center_mass_enclosure=center_mass,
            lambda_remainder_radius=1e-4,
        )
