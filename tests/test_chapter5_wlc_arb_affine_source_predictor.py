import math

import numpy as np
import pytest

from chromonic import chapter5_wlc_arb_affine_thermodynamic_predictor as predictor


def _evaluate(**overrides):
    evaluator = getattr(
        predictor,
        "evaluate_chapter5_wlc_arb_affine_source_predictor",
        None,
    )
    assert callable(evaluator), (
        "the finite represented affine source-derivative interface is missing"
    )
    arguments = {
        "field_coefficients": np.asarray([-0.4, -0.03, 0.0]),
        "field_log_persistence_tangent": np.asarray([-0.02, -0.003, 0.0]),
        "nematic_density": 2.3,
        "nematic_density_log_persistence_tangent": -0.3,
        "lambda_effective": 1.4,
        "lambda_log_persistence_tangent": 0.35,
        "persistence_length": 10.0,
        "log_persistence_half_width": 1e-6,
        "maximum_degree": 6,
        "retained_field_maximum_degree": 4,
        "low_maximum_degree": 4,
        "precision_bits": 128,
        "lambda_remainder_radius": 1e-4,
    }
    arguments.update(overrides)
    return evaluator(**arguments)


def test_affine_source_predictor_preserves_the_isotropic_zero_modes():
    result = _evaluate(
        field_coefficients=np.zeros(3),
        field_log_persistence_tangent=np.zeros(3),
        nematic_density_log_persistence_tangent=0.0,
        lambda_log_persistence_tangent=0.0,
    )

    assert result.closed
    assert result.fixed_mass_mass_residual_derivative_interval[0] <= 0.0
    assert result.fixed_mass_mass_residual_derivative_interval[1] >= 0.0
    # The exact isotropic derivative is zero.  Arb may retain a sub-ulp ball
    # around that value, so test the mathematical zero at a margin far below
    # any physical source scale rather than requiring a zero-radius encoding.
    assert result.low_source_predictor_derivative_upper < 1e-30
    assert result.represented_high_source_predictor_derivative_upper < 1e-30


def test_affine_source_predictor_encloses_nonzero_represented_derivative():
    result = _evaluate()

    assert result.closed
    assert result.low_source_predictor_derivative_upper > 0.0
    assert result.represented_high_source_predictor_derivative_upper > 0.0
    assert result.complete_represented_source_predictor_derivative_upper >= math.hypot(
        result.low_source_predictor_derivative_upper,
        result.represented_high_source_predictor_derivative_upper,
    )
    assert result.low_source_predictor_charge_upper == math.nextafter(
        result.low_source_predictor_derivative_upper
        * result.log_persistence_half_width,
        math.inf,
    )
    assert result.represented_high_source_predictor_charge_upper == math.nextafter(
        result.represented_high_source_predictor_derivative_upper
        * result.log_persistence_half_width,
        math.inf,
    )
    assert result.fixed_mass_source_predictor_derivative_enclosed
    assert not result.continuum_remote_derivative_transferred
    assert not result.source_rectangle_transferred
    assert not result.continuum_branch_tube_certified


def test_affine_source_predictor_rejects_a_nonzero_unretained_tangent():
    with pytest.raises(ValueError, match="vanish above the retained cutoff"):
        _evaluate(
            field_log_persistence_tangent=np.asarray([-0.02, -0.003, 1e-8]),
        )
