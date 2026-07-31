from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_chapter5_wlc_high_cubic_pilot as checker
from scripts import run_chapter5_wlc_quartic_directions_l400 as quartic_runner


def test_smoke_high_cubic_pilot_closes_continuum_source(capsys):
    assert all(
        lower < upper
        for lower, upper in checker.CHAPTER5_HIGH_CUBIC_LOW_CUBE
    )
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_maximum_degree == 400
    assert row.source_root_residual < 1e-8
    assert row.one_high_cubic_finite_projection_enclosed
    assert row.high_base_ball_enclosed
    assert row.high_base_radius >= 0.001665
    assert row.one_high_quartic_finite_projection_enclosed
    assert row.two_high_quartic_finite_projection_enclosed
    assert row.one_high_cubic_projection_tail_enclosed
    assert row.one_high_quartic_projection_tail_enclosed
    assert row.two_high_quartic_projection_tail_enclosed
    assert row.angular_projection_tail_enclosed
    assert row.full_low_ball_enclosed
    assert row.explicit_high_diagonal_trace_upper > 0.0
    assert row.projection_tail_high_trace_upper > 0.0
    assert (
        row.complete_high_response_on_ball_upper
        < row.allowable_high_response_on_ball_upper
    )
    assert row.high_response_projection_tail_enclosed
    assert row.high_block_on_ball_enclosed
    assert row.source_radii_closed
    assert row.source_low_radius == 0.001195
    assert row.source_high_radius == 0.001695
    assert row.source_total_variation_upper < 0.08
    assert row.source_low_invariance_slack_lower > 3.0e-4
    assert row.source_high_invariance_slack_lower > 3.0e-4
    assert row.source_weighted_contraction_upper < 0.73
    assert row.continuum_source_enclosed

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "angular_projection_tail_enclosed=1" in output
    assert "high_block_on_ball_enclosed=1" in output
    assert "source_radii_closed=1" in output
    assert "continuum_source_enclosed=1" in output


def test_high_cubic_pilot_fails_closed_if_source_radii_are_not_closed():
    row = replace(
        checker._evaluate_smoke_row(),
        source_radii_closed=False,
        continuum_source_enclosed=False,
    )

    assert checker._failed_gate(row, expected_full=False) == "source_completion"


def test_high_cubic_pilot_rejects_source_claim_without_positive_slacks():
    row = replace(
        checker._evaluate_smoke_row(),
        source_low_invariance_slack_lower=-1.0e-9,
    )

    assert checker._failed_gate(row, expected_full=False) == "source_completion"


def test_high_cubic_pilot_fails_closed_if_two_high_tail_is_missing():
    row = replace(
        checker._evaluate_smoke_row(),
        two_high_quartic_projection_tail_enclosed=False,
        angular_projection_tail_enclosed=False,
    )

    assert checker._failed_gate(row, expected_full=False) == "finite_projection"


def test_high_cubic_pilot_fails_closed_if_high_response_tail_is_missing():
    row = replace(
        checker._evaluate_smoke_row(),
        high_response_projection_tail_enclosed=False,
        high_block_on_ball_enclosed=False,
    )

    assert checker._failed_gate(row, expected_full=False) == "high_block"


def test_center_low_replay_uses_composite_source_and_direction_signatures(
    monkeypatch,
    tmp_path,
):
    design = checker.low_hessian_runner.chapter5_wlc_symmetric_hessian_direction_design()
    checkpoint = tmp_path / "low-hessian.json"
    records = {}
    for index, direction in enumerate(design.directions):
        value = 0.2 if sum(direction) == 1 else 0.4
        records[str(index)] = {
            "direction": list(direction),
            "lower": value,
            "upper": value,
            "jet_closed": True,
            "elapsed_seconds": 0.0,
        }
    checkpoint.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_signature": "composite-low-hessian-source",
                "design_signature": quartic_runner._direction_signature(
                    design.directions
                ),
                "runtime_versions": {
                    "python": "test",
                    "numpy": "test",
                    "python_flint": "test",
                },
                "total_directions": len(design.directions),
                "results": records,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(checker, "DEFAULT_LOW_HESSIAN_CHECKPOINT", checkpoint)
    monkeypatch.setattr(
        checker.low_hessian_runner,
        "_low_hessian_source_signature",
        lambda source: "composite-low-hessian-source",
    )
    monkeypatch.setattr(
        checker.low_hessian_runner,
        "_source_signature",
        lambda source: "raw-source-only",
    )

    upper, closed = checker._certified_center_low_response(
        SimpleNamespace()
    )

    assert 0.2 <= upper < 0.200000000000001
    assert closed


def test_density_tube_low_replay_uses_distinct_checkpoint_and_signature(
    monkeypatch,
    tmp_path,
):
    design = checker.low_hessian_runner.chapter5_wlc_symmetric_hessian_direction_design()
    checkpoint = tmp_path / "low-hessian-density-tube.json"
    records = {}
    for index, direction in enumerate(design.directions):
        value = 0.2 if sum(direction) == 1 else 0.4
        records[str(index)] = {
            "direction": list(direction),
            "lower": value,
            "upper": value,
            "jet_closed": True,
            "elapsed_seconds": 0.0,
        }
    checkpoint.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_signature": "density-tube-low-hessian-source",
                "design_signature": quartic_runner._direction_signature(
                    design.directions
                ),
                "runtime_versions": {
                    "python": "test",
                    "numpy": "test",
                    "python_flint": "test",
                },
                "total_directions": len(design.directions),
                "results": records,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        checker,
        "DEFAULT_DENSITY_TUBE_LOW_HESSIAN_CHECKPOINT",
        checkpoint,
    )
    monkeypatch.setattr(
        checker.low_hessian_runner,
        "_low_hessian_source_signature",
        lambda source, *, target_density_radius=0.0: (
            "density-tube-low-hessian-source"
            if target_density_radius == 1e-6
            else "wrong-signature"
        ),
    )

    upper, closed = checker._certified_center_low_response(
        SimpleNamespace(),
        target_density_radius=1e-6,
    )

    assert 0.2 <= upper < 0.200000000000001
    assert closed


def test_source_rectangle_density_interval_rejects_invalid_radius():
    with pytest.raises(ValueError, match="target_density_radius"):
        checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            -1e-6
        )


def test_persistence_generator_radii_preserve_the_diffusion_diagonal():
    radii = checker._chapter5_persistence_generator_entrywise_radii(
        dimension=4,
        persistence_length=10.0,
        log_persistence_half_width=1e-5,
    )

    assert radii.shape == (4, 4)
    assert np.count_nonzero(radii - np.diag(np.diag(radii))) == 0
    assert radii[0, 0] == 0.0
    assert radii[3, 3] >= 6 * 7 / 20 * np.expm1(1e-5)


def test_persistence_generator_radii_reject_a_negative_half_width():
    with pytest.raises(ValueError, match="log_persistence_half_width"):
        checker._chapter5_persistence_generator_entrywise_radii(
            dimension=4,
            persistence_length=10.0,
            log_persistence_half_width=-1e-5,
        )


def test_persistence_high_response_rejects_a_negative_half_width():
    with pytest.raises(ValueError, match="log_persistence_half_width"):
        checker.evaluate_chapter5_wlc_persistence_high_response_trace_evidence(
            target_density_radius=5e-6,
            log_persistence_half_width=-1e-5,
        )


def test_persistence_nonlinear_tensor_evidence_rejects_negative_half_width():
    with pytest.raises(ValueError, match="log_persistence_half_width"):
        checker.evaluate_chapter5_wlc_persistence_nonlinear_tensor_evidence(
            target_density_radius=5e-6,
            log_persistence_half_width=-1e-5,
        )


def test_persistence_source_rectangle_evidence_rejects_zero_half_width():
    with pytest.raises(ValueError, match="log_persistence_half_width"):
        checker.evaluate_chapter5_wlc_persistence_source_rectangle_evidence(
            target_density_radius=5e-6,
            log_persistence_half_width=0.0,
        )
