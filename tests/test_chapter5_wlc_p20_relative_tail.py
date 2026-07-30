import numpy as np
import pytest

from chromonic.chapter5_wlc_p20_relative_tail import (
    evaluate_chapter5_wlc_p20_center_residual_budget,
    evaluate_chapter5_wlc_h4_product_algebra_bound,
    evaluate_chapter5_wlc_p20_h2_tail_target,
    evaluate_chapter5_wlc_p20_h4_tail_target,
    evaluate_chapter5_wlc_p20_relative_tail_diagnostic,
)


def test_p20_relative_tail_separates_explicit_and_remote_degrees():
    residuals = np.zeros(20)
    residuals[:10] = 1e-12
    residuals[10:15] = np.array([1e-9, 1e-10, 1e-11, 1e-12, 1e-13])

    result = evaluate_chapter5_wlc_p20_relative_tail_diagnostic(
        retained_maximum_degree=20,
        represented_maximum_degree=40,
        field_residuals=residuals,
        relative_mass_residual=2e-12,
    )

    assert result.first_explicit_tail_degree == 22
    assert result.last_explicit_tail_degree == 40
    assert result.explicit_tail_l2_norm > 1e-9
    assert result.explicit_tail_maximum == pytest.approx(1e-9)
    assert result.explicit_tail_maximum_degree == 22
    assert result.leading_decay_ratios[:4] == pytest.approx((0.1,) * 4)
    assert result.explicit_p22_to_represented_evaluated
    assert not result.remote_tail_enclosed
    assert not result.p20_relative_source_enclosed
    assert not result.continuous_coexistence_root_certified


def test_p20_relative_tail_rejects_a_mismatched_residual_vector():
    with pytest.raises(ValueError, match="represented angular basis"):
        evaluate_chapter5_wlc_p20_relative_tail_diagnostic(
            retained_maximum_degree=20,
            represented_maximum_degree=40,
            field_residuals=np.zeros(19),
            relative_mass_residual=0.0,
        )


def test_p20_relative_tail_does_not_infer_remote_closure_from_decay():
    residuals = np.zeros(200)
    residuals[10:] = np.geomspace(1e-9, 1e-200, 190)

    result = evaluate_chapter5_wlc_p20_relative_tail_diagnostic(
        retained_maximum_degree=20,
        represented_maximum_degree=400,
        field_residuals=residuals,
        relative_mass_residual=0.0,
    )

    assert max(result.leading_decay_ratios) < 0.1
    assert not result.remote_tail_enclosed
    assert result.status == "chapter5_wlc_p20_relative_tail_diagnostic_only"


def test_p20_h2_target_quantifies_the_remaining_remote_budget():
    degrees = np.arange(0, 42, 2)
    normalized_modes = np.exp(-0.25 * degrees)
    normalized_modes[0] = 1.0

    result = evaluate_chapter5_wlc_p20_h2_tail_target(
        represented_maximum_degree=40,
        normalized_segment_modes=normalized_modes,
        molecular_density=2.36,
        angular_excluded_scale=1.0,
        required_energy_residual_upper=1e-4,
    )

    eigenvalues = degrees * (degrees + 1.0)
    expected_explicit = np.sqrt(
        np.sum(eigenvalues**2 * normalized_modes**2)
    )
    assert result.explicit_h2_seminorm_upper >= expected_explicit
    assert result.total_h2_norm_ceiling_lower > 0.0
    assert result.unspent_h2_squared_budget_lower > 0.0
    assert result.conditional_h2_route_feasible
    assert not result.remote_h2_tail_enclosed
    assert not result.remote_energy_tail_enclosed
    assert result.status == "chapter5_wlc_p20_h2_tail_target_open"


def test_p20_h2_target_fails_closed_when_explicit_modes_exhaust_budget():
    result = evaluate_chapter5_wlc_p20_h2_tail_target(
        represented_maximum_degree=40,
        normalized_segment_modes=np.ones(21),
        molecular_density=2.36,
        angular_excluded_scale=1.0,
        required_energy_residual_upper=1e-12,
    )

    assert not result.conditional_h2_route_feasible
    assert result.unspent_h2_squared_budget_lower == 0.0
    assert not result.remote_h2_tail_enclosed


def test_h4_product_algebra_bound_is_finite_and_rigorous():
    result = evaluate_chapter5_wlc_h4_product_algebra_bound(
        explicit_series_cutoff=1000,
    )

    assert result.series_tail_enclosed
    assert 12.0 < result.product_constant_upper < 13.0
    assert result.status == "chapter5_wlc_h4_product_algebra_closed"


def test_p20_h4_target_exposes_semigroup_prefactor_threshold():
    degrees = np.arange(0, 402, 2)
    normalized_modes = np.exp(-0.08 * degrees)
    normalized_modes[0] = 1.0

    result = evaluate_chapter5_wlc_p20_h4_tail_target(
        represented_maximum_degree=400,
        normalized_segment_modes=normalized_modes,
        molecular_density=2.3655135,
        angular_excluded_scale=1.0,
        required_energy_residual_upper=6.95015820249124e-7,
        annealed_tail_gap=0.370015,
        activity_prefactor=1.0,
    )

    assert result.product_algebra.closed
    assert result.explicit_h4_graph_norm_upper > 0.0
    assert result.total_h4_graph_norm_ceiling_lower > 1e7
    assert 1e3 < result.semigroup_h4_prefactor_ceiling_lower < 2e3
    assert result.conditional_h4_route_feasible
    assert not result.semigroup_h4_envelope_enclosed
    assert not result.remote_energy_tail_enclosed
    assert result.status == "chapter5_wlc_p20_h4_semigroup_target_open"


def test_h2_target_rejects_a_second_density_normalization():
    modes = np.zeros(21)
    modes[0] = 1.0 / 2.3655135

    with pytest.raises(ValueError, match="q_0=1"):
        evaluate_chapter5_wlc_p20_h2_tail_target(
            represented_maximum_degree=40,
            normalized_segment_modes=modes,
            molecular_density=2.3655135,
            angular_excluded_scale=1.0,
            required_energy_residual_upper=1e-4,
        )


def test_center_residual_budget_keeps_finite_interval_gate_open():
    result = evaluate_chapter5_wlc_p20_center_residual_budget(
        represented_field_residuals=np.array([2e-9, 1e-10]),
        represented_onsager_eigenvalues=np.array([-2e-4, -1e-4]),
        molecular_density=2.36,
        remote_energy_tail_upper=5e-7,
        required_high_residual_upper=7e-7,
    )

    expected = np.sqrt(
        (2e-9) ** 2 / (2 * 2.36 * 2e-4)
        + (1e-10) ** 2 / (2 * 2.36 * 1e-4)
    )
    assert result.represented_energy_nearest == pytest.approx(expected)
    assert result.candidate_total_energy_upper > 5e-7
    assert result.candidate_total_energy_upper < 7e-7
    assert result.numerical_budget_subordinate
    assert not result.represented_interval_enclosed
    assert not result.multiplier_precision_sufficient
