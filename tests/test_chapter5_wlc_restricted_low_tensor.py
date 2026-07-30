import numpy as np
import pytest

from scripts.check_chapter5_wlc_source_sobolev import _solve_refined_root
from chromonic.chapter5_wlc_restricted_low_tensor import (
    evaluate_chapter5_wlc_restricted_fixed_mass_response_tensor,
)
from chromonic.chapter6_wlc_low_tensor import (
    evaluate_chapter6_wlc_fixed_mass_response_tensor,
)


@pytest.fixture(scope="module")
def baseline_l12_phase():
    return _solve_refined_root(12, None).result.nematic


def test_restricted_tensor_matches_full_tensor_principal_cube(baseline_l12_phase):
    arguments = dict(
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        direction_count=3,
        tensor_steps=(3e-4, 1e-4),
        response_jacobian_steps=(3e-6, 1e-6),
        mass_tolerance=1e-12,
    )
    full = evaluate_chapter6_wlc_fixed_mass_response_tensor(
        baseline_l12_phase,
        **arguments,
    )
    restricted = evaluate_chapter5_wlc_restricted_fixed_mass_response_tensor(
        baseline_l12_phase,
        retained_maximum_degree=6,
        **arguments,
    )

    assert restricted.source_maximum_degree == 12
    assert restricted.retained_maximum_degree == 6
    assert restricted.direction_count == 3
    assert restricted.tensor_estimates.shape == (2, 3, 3, 3)
    assert restricted.tensor_estimates == pytest.approx(
        full.tensor_estimates[:, :3, :3, :3],
        abs=3e-6,
    )
    assert restricted.maximum_mass_residual < 1e-10
    assert restricted.finite_tensor_diagnostic_closed
    assert restricted.center_model_residual_closed
    assert not restricted.higher_direction_variation_included
    assert not restricted.finite_low_tensor_certified


def test_restricted_tensor_can_probe_fewer_directions_than_retained_modes(
    baseline_l12_phase,
):
    result = evaluate_chapter5_wlc_restricted_fixed_mass_response_tensor(
        baseline_l12_phase,
        retained_maximum_degree=8,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        direction_count=2,
        tensor_steps=(3e-4, 1e-4),
        response_jacobian_steps=(3e-6, 1e-6),
    )

    assert result.tensor_estimates.shape == (2, 4, 4, 2)
    assert result.direction_degrees.tolist() == [2, 4]
    assert np.all(result.slice_operator_norms > 0.0)


@pytest.mark.parametrize(
    ("replacement", "error"),
    (
        ({"retained_maximum_degree": 5}, ValueError),
        ({"direction_count": 4}, ValueError),
    ),
)
def test_restricted_tensor_rejects_invalid_controls(
    baseline_l12_phase,
    replacement,
    error,
):
    arguments = dict(
        retained_maximum_degree=6,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        direction_count=3,
        tensor_steps=(3e-4, 1e-4),
        response_jacobian_steps=(3e-6, 1e-6),
    )
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter5_wlc_restricted_fixed_mass_response_tensor(
            baseline_l12_phase,
            **arguments,
        )


def test_restricted_tensor_rejects_source_model_parameter_mismatch(
    baseline_l12_phase,
):
    with pytest.raises(ValueError, match="source does not solve supplied model"):
        evaluate_chapter5_wlc_restricted_fixed_mass_response_tensor(
            baseline_l12_phase,
            retained_maximum_degree=6,
            beta_stacking_energy=0.1,
            angular_excluded_scale=1.0,
            maier_saupe_strength=0.0,
            direction_count=2,
            tensor_steps=(3e-4, 1e-4),
            response_jacobian_steps=(3e-6, 1e-6),
        )
