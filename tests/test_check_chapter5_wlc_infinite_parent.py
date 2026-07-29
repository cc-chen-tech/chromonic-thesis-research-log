from dataclasses import replace
import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "check_chapter5_wlc_infinite_parent.py"
)


def _load_checker():
    assert SCRIPT.exists(), "exact-in-length parent checker is missing"
    spec = importlib.util.spec_from_file_location(
        "check_chapter5_wlc_infinite_parent",
        SCRIPT,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parent_checker_accepts_closed_endpoint_midpoint_rows(capsys):
    checker = _load_checker()
    rows = checker.smoke_rows()

    assert checker.main(rows_evaluator=lambda: rows) == 0
    output = capsys.readouterr().out
    assert "parent_positions=0,0.5,1" in output
    assert "lever_rule_closed=true" in output
    assert "unified_parent_residual_closed=true" in output
    assert "block_triangular_reduction_closed=true" in output
    assert "check=passed: exact-in-length parent tie line closed" in output


def test_parent_checker_fails_closed_on_nonzero_lever_residual(capsys):
    checker = _load_checker()
    rows = list(checker.smoke_rows())
    rows[1] = replace(rows[1], lever_residual=1e-5)

    assert checker.main(rows_evaluator=lambda: tuple(rows)) == 1
    output = capsys.readouterr().out
    assert "lever_rule_closed=false" in output
    assert "unified_parent_residual_closed=false" in output
    assert "check=failed: exact-in-length parent tie line open" in output
