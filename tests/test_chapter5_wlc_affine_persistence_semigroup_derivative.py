import numpy as np
import pytest

from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_affine_semigroup,
    certify_chapter5_wlc_h4_affine_semigroup_field_tail,
)
from chromonic import chapter5_wlc_persistence_semigroup_derivative as derivative_module


def _affine_semigroup():
    return certify_chapter5_wlc_h4_affine_semigroup(
        field_coefficients=np.asarray([-0.4, -0.03]),
        field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
        field_remainder_radii=np.asarray([1e-6, 1e-6]),
        persistence_length=10.0,
        lambda_effective=1.4,
        lambda_log_persistence_tangent=0.35,
        log_persistence_half_width=1e-5,
        lambda_remainder_radius=1e-6,
        required_semigroup_h4_prefactor_upper=1e6,
        ritz_maximum_degree=12,
        spectral_component_count=3,
        exact_generator_maximum_degree=24,
        summation_terminal_degree=120,
        precision_bits=128,
    )


def _evaluate(**overrides):
    evaluator = getattr(
        derivative_module,
        "certify_chapter5_wlc_affine_persistence_semigroup_derivative",
        None,
    )
    assert callable(evaluator), "the affine persistence tail transfer is missing"
    arguments = {
        "affine_semigroup": _affine_semigroup(),
        "field_log_persistence_tangent": np.asarray([-0.02, -0.003]),
        "lambda_log_persistence_tangent": 0.35,
        "molecular_density": 2.3,
        "nematic_density_log_persistence_tangent": -0.1,
        "density_remainder_radius": 1e-6,
        "represented_maximum_degree": 400,
        "angular_excluded_scale": 1.0,
        "required_remote_energy_derivative_upper": 1e12,
    }
    arguments.update(overrides)
    return evaluator(**arguments)


def test_affine_persistence_tail_is_uniform_on_the_operator_interval():
    result = _evaluate()

    assert result.closed
    assert result.first_remote_degree == 402
    assert result.molecular_density_interval[0] > 0.0
    assert result.uniform_tail_gap_lower > 0.0
    assert result.uniform_h2_semigroup_operator_norm_upper > 1.0
    assert result.uniform_direction_h4_to_h2_norm_upper > 0.0
    assert result.uniform_semigroup_derivative_h2_prefactor_upper > 0.0
    assert result.uniform_remote_energy_derivative_upper > 0.0
    assert result.affine_remote_derivative_transferred
    assert not result.source_rectangle_transferred
    assert not result.continuum_branch_tube_certified


def test_affine_persistence_tail_fails_closed_when_the_budget_is_too_small():
    result = _evaluate(required_remote_energy_derivative_upper=1e-30)

    assert not result.closed
    assert not result.affine_remote_derivative_transferred
    assert result.status == "chapter5_wlc_affine_remote_derivative_open"


def test_affine_persistence_tail_rejects_a_density_interval_crossing_zero():
    with pytest.raises(ValueError, match="density interval crosses zero"):
        _evaluate(
            molecular_density=1e-7,
            nematic_density_log_persistence_tangent=-1.0,
        )


def test_affine_persistence_tail_rejects_source_specific_field_tail_charge():
    base = _affine_semigroup()
    tail = certify_chapter5_wlc_h4_affine_semigroup_field_tail(
        affine_semigroup=base,
        first_tail_degree=6,
        tail_field_coefficients=np.asarray([1e-10, -1e-11]),
    )

    with pytest.raises(ValueError, match="affine_semigroup must be closed"):
        _evaluate(affine_semigroup=tail)


def test_l2_remote_transfer_uses_the_fixed_tail_only_as_a_bounded_potential():
    base = _affine_semigroup()
    tail = certify_chapter5_wlc_h4_affine_semigroup_field_tail(
        affine_semigroup=base,
        first_tail_degree=6,
        tail_field_coefficients=np.asarray([1e-10, -1e-11]),
    )
    evaluator = getattr(
        derivative_module,
        "certify_chapter5_wlc_affine_persistence_l2_derivative",
        None,
    )
    assert callable(evaluator), "the bounded-potential L2 transfer is missing"

    result = evaluator(
        affine_semigroup=base,
        fixed_field_tail=tail,
        field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
        lambda_log_persistence_tangent=0.35,
        molecular_density=2.3,
        nematic_density_log_persistence_tangent=-0.1,
        density_remainder_radius=1e-6,
        represented_maximum_degree=400,
        angular_excluded_scale=1.0,
        activity_prefactor=1.0,
        required_remote_energy_derivative_upper=1e12,
    )

    assert not tail.closed
    assert result.closed
    assert result.fixed_tail_l2_bounded_perturbation
    assert result.uniform_tail_gap_lower < base.uniform_tail_gap_lower
    assert result.uniform_source_h2_graph_prefactor_upper > 1.0
    assert result.uniform_normalized_population_l2_derivative_upper > 0.0
    assert result.uniform_interaction_l2_ratio_upper > 0.0
    assert result.affine_remote_derivative_transferred
    assert not result.source_rectangle_transferred
    assert not result.continuum_branch_tube_certified


def test_l2_remote_transfer_fails_closed_if_the_fixed_tail_closes_the_gap():
    base = _affine_semigroup()
    tail = certify_chapter5_wlc_h4_affine_semigroup_field_tail(
        affine_semigroup=base,
        first_tail_degree=6,
        tail_field_coefficients=np.asarray([10.0]),
    )

    with pytest.raises(ValueError, match="fixed field tail closes the spectral gap"):
        derivative_module.certify_chapter5_wlc_affine_persistence_l2_derivative(
            affine_semigroup=base,
            fixed_field_tail=tail,
            field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
            lambda_log_persistence_tangent=0.35,
            molecular_density=2.3,
            nematic_density_log_persistence_tangent=-0.1,
            density_remainder_radius=1e-6,
            represented_maximum_degree=400,
            angular_excluded_scale=1.0,
            activity_prefactor=1.0,
            required_remote_energy_derivative_upper=1e12,
        )
