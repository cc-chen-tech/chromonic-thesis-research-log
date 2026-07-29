from __future__ import annotations

from dataclasses import replace
import importlib
import json
import math


def test_p2468_ball_checker_smoke_closes_without_continuum_promotion(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "initial_retained_box_count=448" in output
    assert "p2468_ball_tensor_tube_enclosed=1" in output
    assert "uniform_reduced_multiplier_transport_enclosed=1" in output
    assert "finite_low_tensor_certified=0" in output
    assert "continuum_source_enclosed=0" in output


def test_checkpoint_replay_rejects_legacy_cells_without_multiplier_tensors(
    tmp_path,
):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    checkpoint = tmp_path / "checkpoint.jsonl"
    legacy = {
        "certificate_id": "chapter6-p2468-cell-v1-prefix120",
        "bounds_key": "legacy",
    }
    enriched = {
        "certificate_id": checker.CHAPTER6_P2468_BALL_CERTIFICATE_ID,
        "bounds_key": "enriched",
        "multiplier_derivative_frobenius_upper": [1.0, 2.0, 3.0, 4.0],
    }
    checkpoint.write_text(
        json.dumps(legacy) + "\n" + json.dumps(enriched) + "\n",
        encoding="utf-8",
    )

    loaded = checker._load_checkpoint(checkpoint)

    assert "legacy" not in loaded
    assert "enriched" in loaded


def test_p2468_ball_checker_accepts_deeper_resumable_cover():
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    arguments = checker._arguments(["--maximum-depth", "5"])
    row = replace(checker._evaluate_smoke_row(), maximum_depth=5)

    assert arguments.maximum_depth == 5
    assert checker._failed_gate(row, expected_full=False) is None


def test_p2468_ball_checker_rejects_terminal_failed_leaf(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            failed_leaf_count=1,
            every_retained_leaf_enclosed=False,
            p2468_ball_tensor_tube_enclosed=False,
            status="open",
        ),
    ) == 1
    assert "check=failed:cover" in capsys.readouterr().out


def test_p2468_ball_checker_rejects_continuum_claim_promotion(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            finite_low_tensor_certified=True,
        ),
    ) == 1
    assert "check=failed:claim_boundary" in capsys.readouterr().out


def test_p2468_ball_checker_rejects_exhausted_correlated_budget(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            maximum_mixed_p8_frobenius_upper=(
                0.9 * row.mixed_fourth_tensor_target
            ),
            maximum_quadratic_tensor_eigenvalue=(
                1.01 * row.quadratic_tensor_ceiling
            ),
            quadratic_tensor_margin_factor=1.0 / 1.01,
            mixed_p8_ball_budget_positive=False,
            correlated_tensor_budget_positive=False,
        ),
    ) == 1
    assert "check=failed:budget" in capsys.readouterr().out


def test_uniform_transport_budget_stays_positive_for_remote_v2_prefix():
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )

    transported, reduction = checker._uniform_fixed_mass_reduction(
        maximum_multiplier_derivative_frobenius_upper=(
            0.0299753393,
            0.8768144824349006,
            16.620399281872906,
            2165.3239775128964,
        ),
        energy_radius=0.012319963762320953,
        mixed_fourth_response_target=2701.73608171408,
    )

    assert transported == (
        0.15019398249872418,
        0.9327315326833863,
        36.575635444298506,
    )
    assert math.isclose(
        reduction.total_fourth_bound,
        2630.6699585488286,
        rel_tol=1e-14,
    )
    assert math.isclose(
        reduction.remaining_transverse_allowance,
        71.06612316525138,
        rel_tol=1e-14,
    )
    assert reduction.conditional_budget_positive


def test_p2468_ball_checker_rejects_exhausted_uniform_transport(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            uniform_nondecaying_fourth_subtotal=(
                1.01 * row.mixed_fourth_tensor_target
            ),
            uniform_remaining_transverse_allowance=(
                -0.01 * row.mixed_fourth_tensor_target
            ),
            uniform_reduced_multiplier_transport_enclosed=False,
        ),
    ) == 1
    assert "check=failed:transport" in capsys.readouterr().out
