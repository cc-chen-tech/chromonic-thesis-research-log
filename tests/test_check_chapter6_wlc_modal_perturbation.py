from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_modal_perturbation as checker


def test_smoke_row_certifies_generators_but_preserves_tensor_boundary():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.p8_l60_generator_embedding_certified
    assert row.larger_than_l60_generator_tail_certified
    assert row.angular_analytic_domain_certified
    assert not row.finite_low_tensor_certified
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity


def test_checker_rejects_continuum_source_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_main_accepts_injected_full_row(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        authoritative_source_evaluated=True,
    )

    assert checker.main([("--mode"), "full"], lambda: row) == 0
    output = capsys.readouterr().out
    assert "p8_l60_generator_embedding_certified=1" in output
    assert "continuum_source_enclosed=0" in output
