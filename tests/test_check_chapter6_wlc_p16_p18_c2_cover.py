from __future__ import annotations

from dataclasses import replace
import gzip
import json

from scripts import check_chapter6_wlc_p16_p18_c2_cover as checker


def _record(
    *,
    bounds,
    leaf_id: str,
    pure: float,
    mixed: float,
    certificate_id: str = checker.CHAPTER6_DEPTH5_CERTIFICATE_ID,
):
    return {
        "certificate_id": certificate_id,
        "leaf_id": leaf_id,
        "depth": 0,
        "bounds": bounds,
        "bounds_key": checker._bounds_key(bounds),
        "ok": True,
        "closed": True,
        "aggregate_length_tail_enclosed": True,
        "pure_p246_frobenius_upper": pure,
        "mixed_p8_frobenius_upper": mixed,
    }


def test_depth5_loader_keeps_only_terminal_budget_leaves(tmp_path):
    checkpoint = tmp_path / "depth5.jsonl.gz"
    passing_bounds = ((-1.0, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.0, 1.0))
    split_parent = ((-1.0, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, 1.0))
    records = (
        _record(
            bounds=passing_bounds,
            leaf_id="pass",
            pure=1.0,
            mixed=1.0,
        ),
        _record(
            bounds=split_parent,
            leaf_id="split",
            pure=10.0,
            mixed=10.0,
        ),
    )
    with gzip.open(checkpoint, "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")

    tasks = checker._load_depth5_leaf_tasks(
        checkpoint,
        quadratic_tensor_ceiling=3.0,
    )

    assert tasks == (("pass", 0, passing_bounds),)


def test_c2_checkpoint_ignores_wrong_certificate_and_keeps_latest(tmp_path):
    checkpoint = tmp_path / "c2.jsonl"
    bounds = ((-1.0, 0.0),) * 4
    first = {
        "certificate_id": checker.CHAPTER6_C2_COVER_CERTIFICATE_ID,
        "bounds_key": checker._bounds_key(bounds),
        "normalized_c2_upper": 2.0,
    }
    latest = {**first, "normalized_c2_upper": 1.0}
    wrong = {
        **first,
        "certificate_id": "wrong",
        "normalized_c2_upper": 0.0,
    }
    checkpoint.write_text(
        "\n".join(map(json.dumps, (first, wrong, latest))) + "\n",
        encoding="utf-8",
    )

    loaded = checker._load_checkpoint(checkpoint)

    assert loaded[checker._bounds_key(bounds)]["normalized_c2_upper"] == 1.0


def test_failed_c2_leaf_splits_along_largest_scaled_width():
    bounds = ((-1.0, 1.0), (-2.0, 2.0), (-1.0, 1.0), (-0.5, 0.5))

    children = checker._refined_children(
        ("leaf", 0, bounds),
        effect_scales=(1.0, 0.4, 0.1, 0.1),
        physical_energy_radius=3.0,
    )

    assert len(children) == 2
    assert children[0][0] == "leaf/0"
    assert children[0][1] == 1
    assert children[0][2][0] == (-1.0, 0.0)
    assert children[1][2][0] == (0.0, 1.0)


def test_p2_p4_presplit_divides_both_axes_by_four():
    radius = 3.0
    bounds = ((-1.0, 1.0), (-2.0, 2.0), (-0.5, 0.5), (-0.25, 0.25))

    tasks = checker._presplit_p2_p4_tasks(
        (("leaf", 0, bounds),),
        divisor=4,
        physical_energy_radius=radius,
    )

    assert len(tasks) == 16
    assert all(task[1] == 0 for task in tasks)
    assert all(task[2][0][1] - task[2][0][0] == 0.5 for task in tasks)
    assert all(task[2][1][1] - task[2][1][0] == 1.0 for task in tasks)
    assert all(task[2][2:] == bounds[2:] for task in tasks)


def test_smoke_cover_closes_without_all_degree_or_continuum_promotion(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.initial_p2_p4_divisor == 1
    assert row.initial_task_count == 478
    assert (
        row.ordered_exponential_backend
        == checker.CHAPTER6_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
    )
    assert row.full_p2468_ball_p16_p18_c2_enclosed
    assert not row.uniform_all_degree_c2_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_p16_p18_c2_enclosed=1" in output
    assert "uniform_all_degree_c2_enclosed=0" in output


def test_presplit_smoke_records_cover_strategy_metadata():
    row = checker._evaluate_smoke_row(initial_p2_p4_divisor=4)

    assert row.initial_p2_p4_divisor == 4
    assert row.initial_task_count == 16 * row.source_leaf_count
    assert checker._failed_gate(row, expected_full=False) is None


def test_cover_defaults_to_the_verified_difficult_cell_refinement_depth():
    arguments = checker._arguments([])

    assert arguments.maximum_refinement_depth == 5
    assert arguments.initial_p2_p4_divisor == 1
    assert "quadratic-v3" in checker.CHAPTER6_C2_COVER_CERTIFICATE_ID


def test_cover_checker_rejects_claim_boundary_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        uniform_all_degree_c2_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
