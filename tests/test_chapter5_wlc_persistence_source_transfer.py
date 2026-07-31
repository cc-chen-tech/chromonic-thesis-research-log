import numpy as np
from types import SimpleNamespace

from chromonic import chapter5_wlc_persistence_source_transfer as transfer_module
from chromonic.chapter5_wlc_arb_affine_thermodynamic_predictor import (
    evaluate_chapter5_wlc_arb_affine_source_predictor,
)
from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_affine_semigroup,
)
from chromonic.chapter5_wlc_persistence_semigroup_derivative import (
    certify_chapter5_wlc_affine_persistence_semigroup_derivative,
)
from chromonic.chapter5_wlc_source_completion import (
    certify_chapter5_wlc_source_completion,
)
from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_p2468_box import (
    Chapter6ArbP2468CorrelatedBoxCell,
)


def _source_completion():
    return certify_chapter5_wlc_source_completion(
        center_low_response_bound=0.1,
        high_response_on_ball=0.1,
        low_residual_bound=1e-8,
        high_residual_bound=1e-8,
        low_radius=0.1,
        high_radius=0.1,
        certified_working_radius=1.0,
        low_cubic_response_bound=0.0,
        high_cubic_response_bound=0.0,
        low_quartic_response_bound=0.0,
        one_high_quartic_response_bound=0.0,
        two_high_quartic_response_bound=0.0,
        center_low_block_certified=True,
        high_block_certified=True,
        residual_certified=True,
        low_cubic_certified=True,
        high_cubic_certified=True,
        low_quartic_certified=True,
        one_high_quartic_certified=True,
        two_high_quartic_certified=True,
        positive_block_structure_certified=True,
    )


def _source_predictor():
    field = np.zeros(10)
    field[:2] = (-0.4, -0.03)
    tangent = np.zeros(10)
    tangent[:2] = (-0.02, -0.003)
    return evaluate_chapter5_wlc_arb_affine_source_predictor(
        field_coefficients=field,
        field_log_persistence_tangent=tangent,
        nematic_density=2.3,
        nematic_density_log_persistence_tangent=-0.1,
        lambda_effective=1.4,
        lambda_log_persistence_tangent=0.35,
        persistence_length=10.0,
        log_persistence_half_width=1e-5,
        maximum_degree=20,
        retained_field_maximum_degree=4,
        low_maximum_degree=4,
        precision_bits=128,
        lambda_remainder_radius=1e-6,
    )


def _remote_derivative():
    affine = certify_chapter5_wlc_h4_affine_semigroup(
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
    return certify_chapter5_wlc_affine_persistence_semigroup_derivative(
        affine_semigroup=affine,
        field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
        lambda_log_persistence_tangent=0.35,
        molecular_density=2.3,
        nematic_density_log_persistence_tangent=-0.1,
        density_remainder_radius=1e-6,
        represented_maximum_degree=20,
        angular_excluded_scale=1.0,
        required_remote_energy_derivative_upper=1e12,
    )


def _quadratic_response_cell(value=0.2):
    arb, _, _ = _load_flint()
    jets = tuple(
        SimpleNamespace(
            closed=True,
            normalized_second_derivative_ball=arb(str(value)),
        )
        for _ in range(10)
    )
    return Chapter6ArbP2468CorrelatedBoxCell(
        coordinate_bounds=((-1e-6, 1e-6),) * 4,
        coordinate_balls=(object(),) * 4,
        affine_multiplier_slopes=(0.0,) * 4,
        lambda_predictor=1.0,
        lambda_domain_ball=object(),
        lambda_newton_image_ball=object(),
        generator_displacement_upper_bound=0.01,
        lambda_displacement_upper_bound=0.01,
        spectral_gap_lower=0.1,
        infinite_geometric_split_length=0,
        susceptibility_ball=object(),
        activity_ball=object(),
        target_molecular_density_ball=object(),
        correlated_common_generator_block_families=(
            (object(), object(), object()),
        ) * 10,
        directional_jets=jets,
        precision_bits=128,
        common_derivative_order=2,
        lambda_interval_newton_enclosed=True,
        susceptibility_positive=True,
        every_correlated_directional_jet_enclosed=True,
        aggregate_length_tail_enclosed=True,
        infinite_length_sum_certified=False,
        length_cutoff_removed=False,
        multiplier_taylor_enclosed=True,
        correlated_common_paths_enclosed=True,
        p2468_correlated_box_cell_enclosed=True,
        p2468_full_box_tensor_enclosed=False,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_arb_p2468_correlated_box_cell_enclosed",
    )
def test_persistence_predictor_residual_fits_inside_source_radii_slack():
    evaluator = getattr(
        transfer_module,
        "certify_chapter5_wlc_persistence_source_predictor_budget",
        None,
    )
    assert callable(evaluator), "the persistence source budget is missing"
    result = evaluator(
        source_completion=_source_completion(),
        represented_source_predictor=_source_predictor(),
        remote_derivative=_remote_derivative(),
    )

    assert result.closed
    assert result.predictor_residual_invariance_enclosed
    assert result.low_invariance_slack_after_predictor > 0.0
    assert result.high_invariance_slack_after_predictor > 0.0
    assert not result.persistence_response_uniform
    assert not result.source_rectangle_transferred
    assert not result.continuum_branch_tube_certified


def test_persistence_predictor_budget_fails_closed_if_remote_charge_wins():
    remote = _remote_derivative()
    remote = type(remote)(
        **{
            **remote.__dict__,
            "uniform_remote_energy_derivative_upper": 1e8,
            "required_remote_energy_derivative_upper": 1e9,
        }
    )
    result = transfer_module.certify_chapter5_wlc_persistence_source_predictor_budget(
        source_completion=_source_completion(),
        represented_source_predictor=_source_predictor(),
        remote_derivative=remote,
    )

    assert not result.closed
    assert not result.predictor_residual_invariance_enclosed
    assert result.status == "chapter5_wlc_persistence_source_predictor_budget_open"


def test_persistence_response_target_converts_slack_to_a_derivative_threshold():
    budget = transfer_module.certify_chapter5_wlc_persistence_source_predictor_budget(
        source_completion=_source_completion(),
        represented_source_predictor=_source_predictor(),
        remote_derivative=_remote_derivative(),
    )
    evaluator = getattr(
        transfer_module,
        "evaluate_chapter5_wlc_persistence_response_target",
        None,
    )
    assert callable(evaluator), "the persistence response target is missing"
    result = evaluator(
        source_completion=_source_completion(),
        predictor_budget=budget,
    )

    assert result.closed
    assert result.allowable_majorant_entry_variation_lower > 0.0
    assert result.required_majorant_derivative_upper > 0.0
    assert result.required_majorant_derivative_upper <= (
        result.allowable_majorant_entry_variation_lower
        / result.log_persistence_half_width
    )
    assert not result.persistence_response_derivative_enclosed
    assert not result.source_rectangle_transferred


def test_structured_low_response_cell_closes_the_persistence_variation():
    evaluator = getattr(
        transfer_module,
        "certify_chapter5_wlc_persistence_low_response_transfer",
        None,
    )
    assert callable(evaluator), "the structured low response transfer is missing"
    result = evaluator(
        correlated_response_cell=_quadratic_response_cell(),
        baseline_center_low_response_upper=0.19,
        required_response_variation_upper=0.02,
    )

    assert result.closed
    assert result.uniform_low_response_upper >= 0.2
    assert 0.0 < result.persistence_response_variation_upper < 0.02
    assert result.structured_persistence_low_response_enclosed
    assert not result.high_response_transferred
    assert not result.source_rectangle_transferred


def test_structured_low_response_cell_fails_closed_above_its_budget():
    result = transfer_module.certify_chapter5_wlc_persistence_low_response_transfer(
        correlated_response_cell=_quadratic_response_cell(),
        baseline_center_low_response_upper=0.19,
        required_response_variation_upper=0.005,
    )

    assert not result.closed
    assert not result.structured_persistence_low_response_enclosed
