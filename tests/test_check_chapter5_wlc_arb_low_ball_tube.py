from types import SimpleNamespace
from unittest.mock import patch

from scripts import check_chapter5_wlc_arb_low_ball_tube as checker


def _tube(**overrides):
    values = {
        "physical_energy_radius": 0.002,
        "initial_counts": (1, 1, 1, 1),
        "maximum_depth": 0,
        "initial_retained_box_count": 1,
        "retained_leaf_count": 1,
        "failed_leaves": (),
        "maximum_total_frobenius_upper": 2.0,
        "maximum_quadratic_tensor_eigenvalue": 3.0,
        "maximum_selected_budget_value": 2.0,
        "budget_metric": "total_frobenius",
        "total_tensor_budget_positive": True,
        "cover_ledger_closed": True,
        "every_retained_leaf_enclosed": True,
        "aggregate_length_tail_enclosed": True,
        "p2468_ball_tensor_tube_enclosed": True,
        "closed": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_low_ball_tube_report_promotes_only_complete_source_bound_cover():
    report = checker.assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=2.365,
        source_context_closed=True,
        maximum_uniform_fourth_response=46.5,
        low_response_variation_budget=0.096,
        center_cubic_certified=True,
        target_directed_rounding_closed=True,
        tube=_tube(),
        authoritative_source_evaluated=True,
    )

    assert report.closed
    assert report.finite_p2468_ball_certified
    assert report.hessian_variation_certified
    assert report.total_hessian_variation_upper < 0.096
    assert report.remaining_variation_margin_lower > 0.0
    assert not report.continuum_source_enclosed
    assert not report.continuum_coercivity
    assert report.status == "chapter5_wlc_arb_low_ball_tube_closed"


def test_low_ball_tube_report_fails_closed_for_unresolved_leaf():
    report = checker.assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=2.365,
        source_context_closed=True,
        maximum_uniform_fourth_response=46.5,
        low_response_variation_budget=0.096,
        center_cubic_certified=True,
        target_directed_rounding_closed=True,
        tube=_tube(
            failed_leaves=(SimpleNamespace(failure_reason="cell_not_closed"),),
            every_retained_leaf_enclosed=False,
            p2468_ball_tensor_tube_enclosed=False,
            closed=False,
        ),
        authoritative_source_evaluated=True,
    )

    assert not report.closed
    assert not report.finite_p2468_ball_certified
    assert not report.hessian_variation_certified
    assert report.failed_leaf_count == 1
    assert report.failed_leaf_reasons == ("cell_not_closed",)
    assert report.status == "chapter5_wlc_arb_low_ball_tube_open"


def test_low_ball_tube_checker_prints_claim_boundary(capsys):
    report = checker.assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=2.365,
        source_context_closed=True,
        maximum_uniform_fourth_response=46.5,
        low_response_variation_budget=0.096,
        center_cubic_certified=True,
        target_directed_rounding_closed=True,
        tube=_tube(),
        authoritative_source_evaluated=False,
    )

    assert checker.main([], evaluator=lambda: report) == 0
    output = capsys.readouterr().out
    assert "finite_p2468_ball_certified=true" in output
    assert "hessian_variation_certified=true" in output
    assert "remaining_variation_margin_lower=" in output
    assert "continuum_source_enclosed=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed" in output


def test_low_ball_tube_report_fails_closed_without_center_cubic_certificate():
    report = checker.assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=2.365,
        source_context_closed=True,
        maximum_uniform_fourth_response=46.5,
        low_response_variation_budget=0.096,
        center_cubic_certified=False,
        target_directed_rounding_closed=True,
        tube=_tube(),
        authoritative_source_evaluated=True,
    )

    assert report.finite_p2468_ball_certified
    assert not report.hessian_variation_certified
    assert not report.closed


def test_full_low_ball_checker_forwards_exact_infinite_length(capsys):
    report = checker.assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=2.365,
        source_context_closed=True,
        maximum_uniform_fourth_response=46.5,
        low_response_variation_budget=0.096,
        center_cubic_certified=True,
        target_directed_rounding_closed=True,
        tube=_tube(),
        authoritative_source_evaluated=True,
    )

    with patch.object(
        checker,
        "_evaluate_full_report",
        return_value=report,
    ) as evaluator:
        assert (
            checker.main(
                [
                    "--mode",
                    "full",
                    "--exact-infinite-length",
                    "--initial-counts",
                    "2,3,4,5",
                    "--maximum-depth",
                    "6",
                    "--lambda-domain-radius",
                    "0.004",
                ],
            )
            == 0
        )

    evaluator.assert_called_once_with(
        exact_infinite_length=True,
        initial_counts=(2, 3, 4, 5),
        maximum_depth=6,
        lambda_domain_radius=0.004,
        worker_count=checker.CHAPTER5_LOW_BALL_DEFAULT_WORKERS,
        checkpoint_path=checker.CHAPTER5_LOW_BALL_DEFAULT_CHECKPOINT,
    )
    assert "check=passed" in capsys.readouterr().out


def test_single_worker_replay_does_not_require_process_semaphores(
    monkeypatch,
    tmp_path,
):
    bounds = ((-0.1, 0.1),) * 4
    outcome = {
        "bounds_key": checker._bounds_key(bounds),
        "ok": True,
    }
    sentinel = object()
    initialized = []
    monkeypatch.setattr(
        checker,
        "load_chapter5_wlc_arb_low_ball_context_from_artifacts",
        lambda **kwargs: SimpleNamespace(physical_energy_radius=0.2),
    )
    monkeypatch.setattr(checker, "_effect_scales", lambda context: (1.0,) * 4)
    monkeypatch.setattr(
        checker,
        "_initial_leaves",
        lambda radius, counts: (("root", 0, bounds),),
    )
    monkeypatch.setattr(
        checker,
        "_load_checkpoint",
        lambda path: {checker._bounds_key(bounds): outcome},
    )
    monkeypatch.setattr(
        checker,
        "_initialize_worker_context",
        lambda: initialized.append(True),
    )
    monkeypatch.setattr(checker, "_outcome_passes", lambda row, ceiling: True)
    monkeypatch.setattr(
        checker,
        "evaluate_chapter6_arb_p2468_ball_tube",
        lambda **kwargs: sentinel,
    )
    monkeypatch.setattr(
        checker,
        "ProcessPoolExecutor",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("single-worker replay created a process pool")
        ),
    )

    result = checker._evaluate_parallel_tube(
        initial_counts=(1, 1, 1, 1),
        maximum_depth=0,
        worker_count=1,
        checkpoint_path=str(tmp_path / "checkpoint.jsonl"),
        fourth_tensor_ceiling=10.0,
    )

    assert result is sentinel
    assert initialized == [True]
