from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from chromonic.chapter5_wlc_arb_low_ball import (
    build_chapter5_wlc_arb_low_ball_context,
    certify_chapter5_wlc_hessian_variation,
    evaluate_chapter5_wlc_arb_low_ball_tube,
    evaluate_chapter5_wlc_arb_low_ball_cell,
    evaluate_chapter5_wlc_arb_low_ball_projection_cell,
    evaluate_chapter5_wlc_hessian_fourth_ceiling,
    evaluate_chapter5_wlc_low_ball_variation_target,
)
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_p2468_anchored_fourth_frame,
)
from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter5_wlc_quartic_reconstruction import (
    chapter5_wlc_quartic_direction_design,
)
from scripts.check_chapter5_wlc_arb_low_ball import (
    load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    main as low_ball_main,
)
from scripts.run_chapter5_wlc_quartic_directions_l400 import (
    Chapter5WLCQuarticSourceData,
    _quartic_source_signature,
    _save_source_cache,
    run_direction_jobs,
)


def _synthetic_multiplier_taylor():
    arb, _, _ = _load_flint()
    frame = chapter6_p2468_anchored_fourth_frame()
    directional = tuple(
        tuple(
            arb(
                sum((axis + 1) * component for axis, component in enumerate(direction))
                / (10.0 * order)
            )
            for direction in frame.directions
        )
        for order in range(1, 5)
    )
    return evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls(
        directional,
        frame,
    )


def _context():
    dimension = 5
    taylor = _synthetic_multiplier_taylor()
    return build_chapter5_wlc_arb_low_ball_context(
        generator=np.eye(dimension),
        gaunt_matrices=np.stack(
            [np.eye(dimension) * (index + 1) for index in range(4)]
        ),
        interaction_weights=(1.0, 0.5, 0.25, 0.125),
        target_molecular_density=2.365,
        physical_energy_radius=0.01,
        reference_spectral_gap=0.2,
        source_lambda=1.3,
        root_max_abs_residual=1e-12,
        multiplier_taylor=taylor,
    )


def test_chapter5_low_ball_context_extracts_certified_linear_predictor():
    context = _context()
    linear = context.multiplier_taylor.homogeneous_polynomials[0]

    assert context.closed
    assert context.frame.dimension == 4
    assert context.generator.shape == (5, 5)
    assert context.gaunt_matrices.shape == (4, 5, 5)
    for axis, slope in enumerate(context.affine_multiplier_slopes):
        alpha = tuple(int(index == axis) for index in range(4))
        assert linear.coefficient_balls[alpha].contains(slope)


def test_chapter5_low_ball_variation_target_rounds_ceiling_downward():
    target = evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=0.00207509192075,
        low_response_variation_budget=0.09649177431506893,
    )

    assert target.closed
    assert target.maximum_uniform_fourth_response < (
        target.low_response_variation_budget / target.physical_energy_radius
    )
    assert (
        target.maximum_uniform_fourth_response * target.physical_energy_radius
        <= target.low_response_variation_budget
    )
    assert target.reconstructed_variation_upper <= target.low_response_variation_budget
    assert target.directed_rounding_closed
    assert not target.finite_low_ball_certified
    assert not target.continuum_source_enclosed


def test_hessian_variation_uses_center_cubic_and_quartic_remainder():
    result = certify_chapter5_wlc_hessian_variation(
        physical_energy_radius=0.002,
        low_response_variation_budget=0.01,
        center_cubic_frobenius_upper=1.5,
        uniform_fourth_frobenius_upper=100.0,
        center_cubic_certified=True,
        uniform_fourth_certified=True,
    )

    assert result.center_cubic_charge_upper >= 0.003
    assert result.quartic_remainder_charge_upper >= 0.0002
    assert result.total_hessian_variation_upper >= 0.0032
    assert result.total_hessian_variation_upper < 0.01
    assert result.center_cubic_certified
    assert result.uniform_fourth_certified
    assert result.hessian_variation_certified
    assert result.closed


def test_hessian_variation_fails_closed_without_uniform_fourth_certificate():
    result = certify_chapter5_wlc_hessian_variation(
        physical_energy_radius=0.002,
        low_response_variation_budget=0.01,
        center_cubic_frobenius_upper=1.5,
        uniform_fourth_frobenius_upper=100.0,
        center_cubic_certified=True,
        uniform_fourth_certified=False,
    )

    assert result.total_hessian_variation_upper < result.low_response_variation_budget
    assert not result.hessian_variation_certified
    assert not result.closed


def test_projection_cell_rejects_unbound_objects():
    with pytest.raises(TypeError, match="context has the wrong type"):
        evaluate_chapter5_wlc_arb_low_ball_projection_cell(
            object(),
            object(),
        )


@pytest.mark.parametrize(
    ("radius", "budget"),
    ((0.0, 1.0), (1.0, 0.0), (float("inf"), 1.0)),
)
def test_chapter5_low_ball_variation_target_rejects_invalid_inputs(
    radius,
    budget,
):
    with pytest.raises(ValueError):
        evaluate_chapter5_wlc_low_ball_variation_target(
            physical_energy_radius=radius,
            low_response_variation_budget=budget,
        )


def test_corrected_fourth_ceiling_charges_the_center_cubic_tensor():
    ceiling = evaluate_chapter5_wlc_hessian_fourth_ceiling(
        physical_energy_radius=0.00207509192075417,
        low_response_variation_budget=0.0964917743151,
        center_cubic_frobenius_upper=2.15062450208,
    )

    assert ceiling.closed
    assert 42744.49 < ceiling.maximum_uniform_fourth_response < 42744.50
    assert ceiling.reconstructed_variation_upper <= (
        ceiling.low_response_variation_budget
    )


def test_chapter5_low_ball_cell_rejects_box_outside_certified_radius():
    context = _context()

    with pytest.raises(ValueError, match="physical energy radius"):
        evaluate_chapter5_wlc_arb_low_ball_cell(
            context,
            coordinate_bounds=((-0.02, 0.02),) * 4,
        )


def test_chapter5_low_ball_cell_passes_source_specific_context_to_engine():
    context = _context()
    sentinel = SimpleNamespace(closed=True)

    with patch(
        "chromonic.chapter5_wlc_arb_low_ball." "evaluate_chapter6_arb_p2468_box_cell",
        return_value=sentinel,
    ) as evaluator:
        result = evaluate_chapter5_wlc_arb_low_ball_cell(
            context,
            coordinate_bounds=((-0.001, 0.001),) * 4,
            lambda_domain_radius=0.02,
            length_cutoff=180,
            precision_bits=160,
        )

    assert result is sentinel
    keyword = evaluator.call_args.kwargs
    assert keyword["target_molecular_density"] == 2.365
    assert keyword["source_lambda"] == 1.3
    assert keyword["lambda_predictor"] == 1.3
    assert keyword["exact_infinite_length"] is False
    assert keyword["length_cutoff"] == 180
    assert keyword["precision_bits"] == 160
    assert keyword["maximum_lambda_recentering_steps"] == 2


def test_chapter5_low_ball_cell_can_remove_length_cutoff_exactly():
    context = _context()
    sentinel = SimpleNamespace(closed=True)

    with patch(
        "chromonic.chapter5_wlc_arb_low_ball." "evaluate_chapter6_arb_p2468_box_cell",
        return_value=sentinel,
    ) as evaluator:
        result = evaluate_chapter5_wlc_arb_low_ball_cell(
            context,
            coordinate_bounds=((-0.001, 0.001),) * 4,
            exact_infinite_length=True,
        )

    assert result is sentinel
    keyword = evaluator.call_args.kwargs
    assert keyword["exact_infinite_length"] is True
    assert keyword["length_cutoff"] == 180


def test_chapter5_low_ball_tube_reuses_only_source_bound_cell_evaluator():
    context = replace(
        _context(),
        generator=np.eye(4),
        gaunt_matrices=np.stack((np.eye(4),) * 4),
    )
    sentinel = SimpleNamespace(closed=False)
    synthetic_projected_cell = SimpleNamespace(closed=True)
    synthetic_lifted_cell = SimpleNamespace(closed=True)
    boundary_bounds = (
        (0.009, 0.01),
        (-0.001, 0.001),
        (-0.001, 0.001),
        (-0.001, 0.001),
    )
    assert (
        sum(max(abs(lower), abs(upper)) ** 2 for lower, upper in boundary_bounds) ** 0.5
        > context.physical_energy_radius
    )

    with (
        patch(
            "chromonic.chapter5_wlc_arb_low_ball."
            "evaluate_chapter6_arb_p2468_box_cell",
            return_value=synthetic_projected_cell,
        ) as cell_evaluator,
        patch(
            "chromonic.chapter5_wlc_arb_low_ball."
            "evaluate_chapter5_wlc_arb_low_ball_projection_cell",
            return_value=synthetic_lifted_cell,
        ) as projection_evaluator,
        patch(
            "chromonic.chapter5_wlc_arb_low_ball."
            "evaluate_chapter6_arb_p2468_ball_tube",
            return_value=sentinel,
        ) as tube_evaluator,
    ):
        result = evaluate_chapter5_wlc_arb_low_ball_tube(
            context,
            mixed_fourth_tensor_target=4.0,
            quadratic_tensor_ceiling=5.0,
            initial_counts=(2, 3, 4, 5),
            maximum_depth=3,
            effect_scales=(1.0, 2.0, 3.0, 4.0),
            lambda_domain_radius=0.02,
            length_cutoff=190,
            precision_bits=160,
            exact_infinite_length=True,
            projected_maximum_degree=2,
        )
        keyword = tube_evaluator.call_args.kwargs
        assert (
            keyword["cell_evaluator"](boundary_bounds)
            is synthetic_lifted_cell
        )

    assert result is sentinel
    assert keyword["physical_energy_radius"] == context.physical_energy_radius
    assert keyword["mixed_fourth_tensor_target"] == 4.0
    assert keyword["quadratic_tensor_ceiling"] == 5.0
    assert keyword["initial_counts"] == (2, 3, 4, 5)
    assert keyword["maximum_depth"] == 3
    assert keyword["effect_scales"] == (1.0, 2.0, 3.0, 4.0)
    assert keyword["budget_metric"] == "total_frobenius"

    cell_keyword = cell_evaluator.call_args.kwargs
    assert cell_keyword["coordinate_bounds"] == boundary_bounds
    assert cell_keyword["generator"].shape == (2, 2)
    assert cell_keyword["target_molecular_density"] == 2.365
    assert cell_keyword["lambda_domain_radius"] == 0.02
    assert cell_keyword["length_cutoff"] == 190
    assert cell_keyword["precision_bits"] == 160
    assert cell_keyword["exact_infinite_length"] is True

    assert projection_evaluator.call_args.args == (
        context,
        synthetic_projected_cell,
    )
    projection_keyword = projection_evaluator.call_args.kwargs
    assert projection_keyword["finite_shell_maximum_degrees"] == (2,)
    assert not projection_keyword["evaluate_positive_full_majorant"]


def test_chapter5_low_ball_tube_rejects_unclosed_context():
    context = _context()
    invalid = replace(context, closed=False)

    with pytest.raises(ValueError, match="context must be closed"):
        evaluate_chapter5_wlc_arb_low_ball_tube(
            invalid,
            mixed_fourth_tensor_target=4.0,
            quadratic_tensor_ceiling=5.0,
        )


def test_chapter5_low_ball_context_loads_only_matching_complete_artifacts(
    tmp_path,
):
    dimension = 201
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(dimension),
        gaunt_top4=np.stack([np.eye(dimension) * (index + 1) for index in range(4)]),
        interaction_weights=np.array([1.0, 0.5, 0.25, 0.125]),
        lambda_effective=1.3,
        molecular_density=2.365,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    source_path = tmp_path / "source.npz"
    checkpoint_path = tmp_path / "checkpoint.json"
    _save_source_cache(source_path, source)
    design = chapter5_wlc_quartic_direction_design()

    def evaluator(index, direction):
        value = sum((axis + 1) * component for axis, component in enumerate(direction))
        return {
            "lower": value - 0.01,
            "upper": value + 0.01,
            "multiplier_coefficient_intervals": [
                [value / order - 0.01, value / order + 0.01] for order in range(1, 5)
            ],
            "jet_closed": True,
            "elapsed_seconds": float(index),
        }

    run_direction_jobs(
        checkpoint_path=checkpoint_path,
        source_signature=_quartic_source_signature(source),
        directions=design.directions,
        evaluator=evaluator,
        require_multiplier_coefficients=True,
    )

    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        source_cache_path=source_path,
        quartic_checkpoint_path=checkpoint_path,
        physical_energy_radius=0.002,
    )

    assert context.closed
    assert context.target_molecular_density == source.molecular_density
    assert context.source_lambda == source.lambda_effective
    assert context.physical_energy_radius == 0.002


def test_chapter5_low_ball_context_replays_checkpoint_generation_runtime(
    tmp_path,
):
    dimension = 201
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(dimension),
        gaunt_top4=np.stack(
            [np.eye(dimension) * (index + 1) for index in range(4)]
        ),
        interaction_weights=np.array([1.0, 0.5, 0.25, 0.125]),
        lambda_effective=1.3,
        molecular_density=2.365,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    source_path = tmp_path / "source.npz"
    checkpoint_path = tmp_path / "checkpoint.json"
    _save_source_cache(source_path, source)
    design = chapter5_wlc_quartic_direction_design()

    def evaluator(index, direction):
        value = sum(
            (axis + 1) * component
            for axis, component in enumerate(direction)
        )
        return {
            "lower": value - 0.01,
            "upper": value + 0.01,
            "multiplier_coefficient_intervals": [
                [value / order - 0.01, value / order + 0.01]
                for order in range(1, 5)
            ],
            "jet_closed": True,
            "elapsed_seconds": float(index),
        }

    run_direction_jobs(
        checkpoint_path=checkpoint_path,
        source_signature=_quartic_source_signature(source),
        directions=design.directions,
        evaluator=evaluator,
        require_multiplier_coefficients=True,
    )
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    payload["runtime_versions"] = {
        "python": "3.9.6",
        "numpy": "2.0.2",
        "python_flint": "0.6.0",
    }
    checkpoint_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        source_cache_path=source_path,
        quartic_checkpoint_path=checkpoint_path,
        physical_energy_radius=0.002,
    )

    assert context.closed


def test_chapter5_low_ball_context_binds_exact_multiplier_checkpoint(
    tmp_path,
):
    dimension = 201
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(dimension),
        gaunt_top4=np.stack(
            [np.eye(dimension) * (index + 1) for index in range(4)]
        ),
        interaction_weights=np.array([1.0, 0.5, 0.25, 0.125]),
        lambda_effective=1.3,
        molecular_density=2.365,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    source_path = tmp_path / "source.npz"
    checkpoint_path = tmp_path / "exact-checkpoint.json"
    _save_source_cache(source_path, source)
    design = chapter5_wlc_quartic_direction_design()

    def evaluator(index, direction):
        value = sum(
            (axis + 1) * component
            for axis, component in enumerate(direction)
        )
        return {
            "lower": value - 0.01,
            "upper": value + 0.01,
            "multiplier_coefficient_intervals": [
                [value / order - 0.01, value / order + 0.01]
                for order in range(1, 5)
            ],
            "jet_closed": True,
            "elapsed_seconds": float(index),
        }

    run_direction_jobs(
        checkpoint_path=checkpoint_path,
        source_signature=_quartic_source_signature(
            source,
            exact_infinite_length=True,
        ),
        directions=design.directions,
        evaluator=evaluator,
        require_multiplier_coefficients=True,
    )

    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        source_cache_path=source_path,
        quartic_checkpoint_path=checkpoint_path,
        physical_energy_radius=0.002,
        exact_infinite_length=True,
    )

    assert context.closed
    assert context.target_molecular_density == source.molecular_density


def test_chapter5_low_ball_checker_reports_incomplete_artifact_without_traceback(
    capsys,
):
    with patch(
        "scripts.check_chapter5_wlc_arb_low_ball."
        "load_chapter5_wlc_arb_low_ball_context_from_artifacts",
        side_effect=ValueError("checkpoint is incomplete: 3/35 directions"),
    ):
        exit_code = low_ball_main([])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "check=failed" in output
    assert "3/35 directions" in output


def test_chapter5_low_ball_context_checker_forwards_exact_replay(capsys):
    with patch(
        "scripts.check_chapter5_wlc_arb_low_ball."
        "load_chapter5_wlc_arb_low_ball_context_from_artifacts",
        return_value=_context(),
    ) as loader:
        assert low_ball_main(["--exact-infinite-length"]) == 0

    assert loader.call_args.kwargs["exact_infinite_length"] is True
    assert "check=passed" in capsys.readouterr().out
