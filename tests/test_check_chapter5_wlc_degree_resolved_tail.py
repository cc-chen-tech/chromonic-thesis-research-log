from dataclasses import replace

from chromonic.chapter5_wlc_degree_resolved_tail import (
    Chapter5WLCSignedOrderResponse,
    assemble_chapter5_wlc_degree_shell_response,
)
from scripts import check_chapter5_wlc_arb_full_sphere_finite as finite_checker
from scripts import check_chapter5_wlc_degree_resolved_tail as checker


def _provenance():
    return finite_checker.evaluate_chapter5_wlc_arb_finite_provenance(
        source_cache_signature="a" * 64,
        source_maximum_degree=400,
        requested_maximum_degree=16,
        represented_maximum_degree=16,
        polar_quadrature_order=40,
        azimuthal_quadrature_order=120,
        precision_bits=128,
        signed_orders=tuple(range(-16, 17)),
    )


def _shell(degree: int, *, source_signature: str = "a" * 64):
    provenance = _provenance()
    responses = tuple(
        Chapter5WLCSignedOrderResponse(
            signed_order=order,
            diagonal_response_lower=0.5e-4,
            diagonal_response_upper=1e-4,
            interval_radius=1e-12,
            response_ball_closed=True,
            source_signature=source_signature,
            evaluator_signature=provenance.evaluator_signature,
        )
        for order in range(-degree, degree + 1)
    )
    return assemble_chapter5_wlc_degree_shell_response(
        shell_degree=degree,
        requested_maximum_degree=16,
        represented_maximum_degree=16,
        polar_quadrature_order=40,
        azimuthal_quadrature_order=120,
        precision_bits=128,
        signed_order_responses=responses,
    )


def _evidence(
    *,
    shell_degrees=(14, 16),
    shells=None,
    finite_source_closed: bool = True,
    source_rectangle_transferred: bool = False,
    remote_tail_enclosed: bool = False,
    continuum_coercivity: bool = False,
):
    if shells is None:
        shells = (_shell(14), _shell(16))
    return checker.Chapter5WLCDegreeResolvedFiniteEvidence(
        provenance=_provenance(),
        finite_source_closed=finite_source_closed,
        first_explicit_degree=14,
        maximum_explicit_degree=16,
        shell_degrees=shell_degrees,
        shells=shells,
        finite_shells_enclosed=True,
        source_rectangle_transferred=source_rectangle_transferred,
        remote_tail_enclosed=remote_tail_enclosed,
        continuum_goldstone_quotient=False,
        continuum_coercivity=continuum_coercivity,
        status="chapter5_wlc_degree_resolved_finite_shells_enclosed",
    )


def test_checker_reports_finite_shells_without_promoting_continuum(capsys):
    assert checker.main(
        ["--mode", "full", "--maximum-explicit-degree", "16"],
        evidence_evaluator=lambda maximum_degree: _evidence(),
    ) == 0

    output = capsys.readouterr().out
    assert "shell_degree=14" in output
    assert "shell_degree=16" in output
    assert "finite_source_closed=true" in output
    assert "finite_shells_enclosed=true" in output
    assert "source_rectangle_transferred=false" in output
    assert "remote_tail_enclosed=false" in output
    assert "continuum_goldstone_quotient=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed: finite degree-resolved shells enclosed" in output


def test_checker_rejects_duplicated_shell_evidence(capsys):
    duplicate = _evidence(
        shell_degrees=(14, 14),
        shells=(_shell(14), _shell(14)),
    )
    assert checker.main(
        ["--maximum-explicit-degree", "16"],
        evidence_evaluator=lambda maximum_degree: duplicate,
    ) == 1

    assert "first_failed_gate=finite_shell_inventory" in capsys.readouterr().out


def test_checker_rejects_conflicting_claim_markers(capsys):
    promoted = _evidence(
        source_rectangle_transferred=True,
        remote_tail_enclosed=True,
        continuum_coercivity=True,
    )
    assert checker.main(
        ["--maximum-explicit-degree", "16"],
        evidence_evaluator=lambda maximum_degree: promoted,
    ) == 1

    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out


def test_checker_rejects_source_signature_mismatch(capsys):
    mismatched = _evidence(shells=(_shell(14, source_signature="c" * 64), _shell(16)))
    assert checker.main(
        ["--maximum-explicit-degree", "16"],
        evidence_evaluator=lambda maximum_degree: mismatched,
    ) == 1

    assert "first_failed_gate=finite_shell_inventory" in capsys.readouterr().out


def test_checker_rejects_a_deflated_trace_summary(capsys):
    shell = _shell(14)
    deflated = replace(
        shell,
        center_trace_upper=0.5 * shell.center_trace_upper,
        rectangle_trace_upper=0.5 * shell.center_trace_upper,
    )
    evidence = _evidence(shells=(deflated, _shell(16)))
    assert checker.main(
        ["--maximum-explicit-degree", "16"],
        evidence_evaluator=lambda maximum_degree: evidence,
    ) == 1

    assert "first_failed_gate=finite_shell_inventory" in capsys.readouterr().out


def test_checker_rejects_a_requested_cutoff_different_from_evidence(capsys):
    assert checker.main(
        ["--maximum-explicit-degree", "14"],
        evidence_evaluator=lambda maximum_degree: _evidence(),
    ) == 1

    assert "first_failed_gate=finite_shell_inventory" in capsys.readouterr().out


def test_checker_rejects_shells_evaluated_at_an_open_finite_source(capsys):
    evidence = _evidence(finite_source_closed=False)
    assert checker.main(
        ["--maximum-explicit-degree", "16"],
        evidence_evaluator=lambda maximum_degree: evidence,
    ) == 1

    assert "first_failed_gate=finite_shell_inventory" in capsys.readouterr().out
