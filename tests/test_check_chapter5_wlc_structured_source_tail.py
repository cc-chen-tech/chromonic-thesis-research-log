from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np

from scripts import check_chapter5_wlc_structured_source_tail as checker


def _row(*, authoritative: bool = False):
    matrix = np.array(
        (
            (0.001, 0.002, 0.003),
            (0.002, 0.004, 0.005),
            (0.003, 0.005, 0.006),
        ),
        dtype=float,
    )
    return checker.Chapter5WLCStructuredSourceTailRow(
        persistence_length=10.0,
        molecular_density=2.365513476625477,
        source_maximum_degree=100,
        buffer_maximum_degree=200,
        explicit_tail_terminal_degree=400,
        finite_audit_degree=600,
        remainder_linf_upper=0.001,
        full_tail_linf_upper=0.006,
        shell_operator_norm_upper=matrix,
        every_finite_block_norm_enclosed=True,
        gaunt_selection_rules_consumed=True,
        structured_source_tail_coupling_enclosed=True,
        authoritative_source_evaluated=authoritative,
        continuum_source_enclosed=False,
        continuum_angular_error_certified=False,
        status="chapter5_wlc_structured_source_tail_closed",
    )


def test_smoke_checker_preserves_the_continuum_claim_boundary():
    output = io.StringIO()
    with redirect_stdout(output):
        exit_code = checker.main([], evaluator=lambda: _row())

    assert exit_code == 0
    text = output.getvalue()
    assert "structured_source_tail_coupling_enclosed=true" in text
    assert "authoritative_source_evaluated=false" in text
    assert "continuum_source_enclosed=false" in text
    assert "continuum_angular_error_certified=false" in text
    assert "check=passed: Chapter 5 structured source-tail shell closed" in text


def test_full_mode_rejects_a_non_authoritative_injected_row():
    output = io.StringIO()
    with redirect_stdout(output):
        exit_code = checker.main(
            ["--mode", "full"],
            evaluator=lambda: _row(authoritative=False),
        )

    assert exit_code == 1
    assert "check=failed: authoritative source was not evaluated" in (
        output.getvalue()
    )


def test_report_rejects_a_promoted_continuum_flag():
    row = _row()
    promoted = checker.Chapter5WLCStructuredSourceTailRow(
        **{
            **row.__dict__,
            "continuum_source_enclosed": True,
        }
    )

    assert not promoted.closed
