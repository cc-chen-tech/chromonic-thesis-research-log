import math

import numpy as np
import pytest

from chromonic import chapter5_wlc_h4_semigroup as semigroup_module


def _evaluate(**overrides):
    evaluator = getattr(
        semigroup_module,
        "certify_chapter5_wlc_h4_affine_semigroup",
        None,
    )
    assert callable(evaluator), "the affine H4 semigroup enclosure is missing"
    arguments = {
        "field_coefficients": np.asarray([-0.4, -0.03]),
        "field_log_persistence_tangent": np.asarray([-0.02, -0.003]),
        "field_remainder_radii": np.asarray([1e-6, 1e-6]),
        "persistence_length": 10.0,
        "lambda_effective": 1.4,
        "lambda_log_persistence_tangent": 0.35,
        "log_persistence_half_width": 1e-5,
        "lambda_remainder_radius": 1e-6,
        "required_semigroup_h4_prefactor_upper": 1e6,
        "ritz_maximum_degree": 12,
        "spectral_component_count": 3,
        "exact_generator_maximum_degree": 24,
        "summation_terminal_degree": 120,
        "precision_bits": 128,
    }
    arguments.update(overrides)
    return evaluator(**arguments)


def test_affine_semigroup_encloses_the_whole_parameter_interval():
    result = _evaluate()

    assert result.closed
    assert result.persistence_length_interval[0] <= 10.0 * math.exp(-1e-5)
    assert result.persistence_length_interval[1] >= 10.0 * math.exp(1e-5)
    assert result.lambda_effective_interval[0] <= 1.4 - 4.5e-6
    assert result.lambda_effective_interval[1] >= 1.4 + 4.5e-6
    assert np.all(result.field_coefficient_radii > 1e-6)
    assert result.uniform_tail_gap_lower > 0.0
    assert result.uniform_semigroup_h2_prefactor_upper > 0.0
    assert result.uniform_semigroup_h4_prefactor_upper > 0.0
    assert result.affine_operator_interval_enclosed
    assert not result.source_rectangle_transferred
    assert not result.continuum_branch_tube_certified


def test_affine_semigroup_charges_the_parameter_width_against_the_gap():
    center = semigroup_module.certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=np.asarray([-0.4, -0.03]),
        persistence_length=10.0,
        lambda_effective=1.4,
        required_semigroup_h4_prefactor_upper=1e6,
        ritz_maximum_degree=12,
        spectral_component_count=3,
        exact_generator_maximum_degree=24,
        summation_terminal_degree=120,
        precision_bits=128,
    )
    result = _evaluate()

    assert result.uniform_tail_gap_lower < center.tail_gap_lower
    assert result.uniform_semigroup_h4_prefactor_upper >= (
        result.uniform_semigroup_h2_prefactor_upper
    )


def test_affine_semigroup_rejects_a_misaligned_field_tangent():
    with pytest.raises(ValueError, match="matching finite vectors"):
        _evaluate(field_log_persistence_tangent=np.asarray([-0.02]))


def test_affine_semigroup_rejects_misaligned_field_remainder_radii():
    with pytest.raises(ValueError, match="matching finite nonnegative radii"):
        _evaluate(field_remainder_radii=np.asarray([1e-6]))


def test_affine_semigroup_field_tail_diagnostic_fails_without_operator_bound():
    evaluator = getattr(
        semigroup_module,
        "certify_chapter5_wlc_h4_affine_semigroup_field_tail",
        None,
    )
    assert callable(evaluator), "the fixed high-field tail transfer is missing"
    base = _evaluate()
    result = evaluator(
        affine_semigroup=base,
        first_tail_degree=6,
        tail_field_coefficients=np.asarray([1e-10, -1e-11]),
    )

    assert not result.closed
    assert result.first_tail_degree == 6
    assert result.tail_field_h4_norm_upper > 0.0
    assert result.h2_multiplication_norm_upper > 0.0
    assert result.h4_multiplication_norm_upper > 0.0
    assert result.uniform_tail_gap_lower < base.uniform_tail_gap_lower
    assert not result.operator_semigroup_bound_available
    assert not result.fixed_high_field_tail_transferred
    assert not result.source_rectangle_transferred
    assert result.status == "chapter5_wlc_h4_affine_field_tail_open"


def test_affine_field_tail_uses_orthonormal_legendre_coefficients():
    coefficient = 1e-10
    result = semigroup_module.certify_chapter5_wlc_h4_affine_semigroup_field_tail(
        affine_semigroup=_evaluate(),
        first_tail_degree=6,
        tail_field_coefficients=np.asarray([coefficient]),
    )

    graph = 1.0 + 6.0 * 7.0
    assert result.tail_field_h4_norm_upper >= coefficient * graph**2
    assert result.tail_field_value_linf_upper >= coefficient * math.sqrt(13.0)
