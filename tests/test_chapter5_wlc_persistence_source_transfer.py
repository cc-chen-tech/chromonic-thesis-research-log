import numpy as np
from types import SimpleNamespace

from chromonic import chapter5_wlc_persistence_source_transfer as transfer_module
from chromonic.chapter5_wlc_arb_affine_thermodynamic_predictor import (
    evaluate_chapter5_wlc_arb_affine_source_predictor,
)
from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_affine_semigroup,
    certify_chapter5_wlc_h4_affine_semigroup_field_tail,
)
from chromonic.chapter5_wlc_persistence_semigroup_derivative import (
    certify_chapter5_wlc_affine_persistence_semigroup_derivative,
    certify_chapter5_wlc_affine_persistence_l2_derivative,
)
from chromonic.chapter5_wlc_source_completion import (
    certify_chapter5_wlc_source_completion,
)
from chromonic.chapter5_wlc_high_block_trace import (
    certify_chapter5_wlc_high_block_trace,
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


def _remote_l2_derivative():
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
    tail = certify_chapter5_wlc_h4_affine_semigroup_field_tail(
        affine_semigroup=affine,
        first_tail_degree=6,
        tail_field_coefficients=np.asarray([1e-10, -1e-11]),
    )
    return certify_chapter5_wlc_affine_persistence_l2_derivative(
        affine_semigroup=affine,
        fixed_field_tail=tail,
        field_log_persistence_tangent=np.asarray([-0.02, -0.003]),
        lambda_log_persistence_tangent=0.35,
        molecular_density=2.3,
        nematic_density_log_persistence_tangent=-0.1,
        density_remainder_radius=1e-6,
        represented_maximum_degree=20,
        angular_excluded_scale=1.0,
        activity_prefactor=1.0,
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


def test_persistence_predictor_accepts_the_closed_l2_remote_transfer():
    result = transfer_module.certify_chapter5_wlc_persistence_source_predictor_budget(
        source_completion=_source_completion(),
        represented_source_predictor=_source_predictor(),
        remote_derivative=_remote_l2_derivative(),
    )

    assert result.closed
    assert result.remote_affine_derivative_transferred
    assert result.predictor_residual_invariance_enclosed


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


def test_correlated_persistence_direction_adds_only_one_scalar_variation():
    base = transfer_module.certify_chapter5_wlc_persistence_low_response_transfer(
        correlated_response_cell=_quadratic_response_cell(),
        baseline_center_low_response_upper=0.19,
        required_response_variation_upper=0.02,
    )
    evaluator = getattr(
        transfer_module,
        "certify_chapter5_wlc_correlated_persistence_low_response_transfer",
        None,
    )
    assert callable(evaluator), "the correlated persistence transfer is missing"
    result = evaluator(
        base_response_transfer=base,
        log_persistence_half_width=1e-5,
        directional_response_frobenius_upper=100.0,
        required_response_variation_upper=0.02,
    )

    assert result.closed
    assert result.correlated_persistence_direction_enclosed
    assert result.directional_response_variation_upper <= 0.002000000000001
    assert result.persistence_response_variation_upper >= (
        result.base_response_variation_upper
        + result.directional_response_variation_upper
    )
    assert result.persistence_response_variation_upper < 0.02
    assert not result.source_rectangle_transferred


def test_correlated_persistence_direction_fails_closed_above_budget():
    base = transfer_module.certify_chapter5_wlc_persistence_low_response_transfer(
        correlated_response_cell=_quadratic_response_cell(),
        baseline_center_low_response_upper=0.19,
        required_response_variation_upper=0.02,
    )
    result = (
        transfer_module
        .certify_chapter5_wlc_correlated_persistence_low_response_transfer(
            base_response_transfer=base,
            log_persistence_half_width=1e-5,
            directional_response_frobenius_upper=1000.0,
            required_response_variation_upper=0.02,
        )
    )

    assert not result.closed
    assert not result.structured_persistence_low_response_enclosed


def test_correlated_persistence_direction_accepts_sharp_l400_base_evidence():
    result = (
        transfer_module
        .certify_chapter5_wlc_correlated_persistence_low_response_transfer(
            baseline_center_low_response_upper=0.19,
            base_uniform_low_response_upper=0.2,
            base_response_cell_enclosed=True,
            log_persistence_half_width=1e-5,
            directional_response_frobenius_upper=100.0,
            required_response_variation_upper=0.02,
        )
    )

    assert result.closed
    assert result.base_uniform_low_response_upper == 0.2
    assert result.base_response_variation_upper >= 0.01
    assert result.correlated_persistence_direction_enclosed


def test_persistence_nonlinear_tensor_transfer_preserves_every_enclosure():
    evaluator = getattr(
        transfer_module,
        "certify_chapter5_wlc_persistence_nonlinear_tensor_transfer",
        None,
    )
    assert callable(evaluator), "the persistence nonlinear transfer is missing"
    result = evaluator(
        log_persistence_half_width=1e-5,
        low_cubic_response_upper=3.0,
        low_quartic_response_upper=1000.0,
        one_high_cubic_response_upper=50.0,
        one_high_quartic_response_upper=2000.0,
        two_high_quartic_response_upper=1000.0,
        low_cubic_enclosed=True,
        low_quartic_enclosed=True,
        one_high_cubic_enclosed=True,
        one_high_quartic_enclosed=True,
        two_high_quartic_enclosed=True,
    )

    assert result.closed
    assert result.persistence_nonlinear_tensors_enclosed
    assert not result.source_rectangle_transferred
    assert not result.continuum_branch_tube_certified


def test_persistence_nonlinear_tensor_transfer_fails_closed_if_one_is_open():
    result = (
        transfer_module.certify_chapter5_wlc_persistence_nonlinear_tensor_transfer(
            log_persistence_half_width=1e-5,
            low_cubic_response_upper=3.0,
            low_quartic_response_upper=1000.0,
            one_high_cubic_response_upper=50.0,
            one_high_quartic_response_upper=2000.0,
            two_high_quartic_response_upper=1000.0,
            low_cubic_enclosed=True,
            low_quartic_enclosed=True,
            one_high_cubic_enclosed=False,
            one_high_quartic_enclosed=True,
            two_high_quartic_enclosed=True,
        )
    )

    assert not result.closed
    assert not result.persistence_nonlinear_tensors_enclosed
    assert result.status == "chapter5_wlc_persistence_nonlinear_tensors_open"


def test_persistence_source_rectangle_requires_every_uniform_component():
    predictor_budget = (
        transfer_module.certify_chapter5_wlc_persistence_source_predictor_budget(
            source_completion=_source_completion(),
            represented_source_predictor=_source_predictor(),
            remote_derivative=_remote_derivative(),
        )
    )
    low_response = transfer_module.certify_chapter5_wlc_persistence_low_response_transfer(
        correlated_response_cell=_quadratic_response_cell(),
        baseline_center_low_response_upper=0.19,
        required_response_variation_upper=0.02,
    )
    nonlinear = (
        transfer_module.certify_chapter5_wlc_persistence_nonlinear_tensor_transfer(
            log_persistence_half_width=1e-5,
            low_cubic_response_upper=3.0,
            low_quartic_response_upper=1000.0,
            one_high_cubic_response_upper=50.0,
            one_high_quartic_response_upper=2000.0,
            two_high_quartic_response_upper=1000.0,
            low_cubic_enclosed=True,
            low_quartic_enclosed=True,
            one_high_cubic_enclosed=True,
            one_high_quartic_enclosed=True,
            two_high_quartic_enclosed=True,
        )
    )
    high_response = certify_chapter5_wlc_high_block_trace(
        high_degrees=(10,),
        normalized_diagonal_response_uppers=(0.1,),
        generator_weight_square_uppers=(0.01,),
        total_weight_square_sum_upper=0.02,
        projection_tail_normalized_response_upper=0.1,
        every_explicit_diagonal_enclosed=True,
        total_weight_tail_enclosed=True,
        projection_tail_enclosed=True,
        positive_fixed_mass_response_certified=True,
    )
    evaluator = getattr(
        transfer_module,
        "certify_chapter5_wlc_persistence_source_rectangle",
        None,
    )
    assert callable(evaluator), "the persistence source rectangle gate is missing"
    result = evaluator(
        baseline_persistence_length=10.0,
        source_completion=_source_completion(),
        predictor_budget=predictor_budget,
        low_response_transfer=low_response,
        high_response_transfer=high_response,
        nonlinear_tensor_transfer=nonlinear,
    )

    assert result.closed
    assert result.persistence_length_interval[0] < 10.0
    assert result.persistence_length_interval[1] > 10.0
    assert result.source_rectangle_transferred
    assert not result.thermodynamic_transfer_enclosed
    assert not result.continuum_branch_tube_certified
