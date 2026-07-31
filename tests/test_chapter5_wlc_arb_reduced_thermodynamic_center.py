import math

import numpy as np

from chromonic.chapter5_wlc_arb_reduced_thermodynamic_center import (
    evaluate_chapter5_wlc_arb_reduced_thermodynamic_center,
)


def test_arb_reduced_center_encloses_a_diagonal_fixed_mass_state():
    ratio = math.exp(-1.0)
    density = ratio / (1.0 - ratio) ** 2
    result = evaluate_chapter5_wlc_arb_reduced_thermodynamic_center(
        generator=np.diag([0.0, -0.3]),
        field_coefficients=np.asarray([0.0]),
        lambda_effective=1.0,
        nematic_molecular_density=density,
        isotropic_molecular_density=0.7,
        precision_bits=128,
        lambda_domain_radius=1e-8,
    )

    assert result.closed
    assert result.fixed_mass_lambda_enclosed
    assert result.mass_constraint_enclosed
    assert result.multiplier_residual_interval[0] <= (
        result.multiplier_residual_interval[1]
    )
    assert result.common_tangent_residual_interval[0] <= (
        result.common_tangent_residual_interval[1]
    )


def test_arb_reduced_center_rejects_a_wrong_generator_dimension():
    try:
        evaluate_chapter5_wlc_arb_reduced_thermodynamic_center(
            generator=np.eye(3),
            field_coefficients=np.asarray([0.0]),
            lambda_effective=1.0,
            nematic_molecular_density=1.0,
            isotropic_molecular_density=0.7,
            precision_bits=128,
            lambda_domain_radius=1e-8,
        )
    except ValueError as error:
        assert "field_coefficients" in str(error)
    else:
        raise AssertionError("invalid generator dimension was accepted")
