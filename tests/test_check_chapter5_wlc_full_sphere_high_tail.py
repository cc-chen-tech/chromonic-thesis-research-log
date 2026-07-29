from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from chromonic.chapter5_wlc_full_sphere_tail import (
    certify_chapter5_wlc_full_sphere_high_tail,
)
from scripts import check_chapter5_wlc_full_sphere_high_tail as checker


def _result(
    *,
    source_closed=True,
    majorant_closed=True,
    retained_replayed=True,
    signatures_match=True,
    rectangles_match=True,
    promote=False,
    inflate_lower=False,
):
    evidence = SimpleNamespace(
        closed=True,
        source_signature="a" * 64,
        base_comparison_matrix=np.array([[-0.7]]),
        source_low_radius=0.001195,
        source_high_radius=0.001695,
        molecular_density=2.36551231444,
    )
    majorant = SimpleNamespace(
        closed=majorant_closed,
        normalized_grand_response_upper=317.0,
        base_comparison_spectral_upper=-0.2,
        comparison_gap_lower=0.2,
        fixed_mass_dominated_by_grand_response=True,
        full_sphere_insertion_envelope_consumed=True,
    )
    certificate = certify_chapter5_wlc_full_sphere_high_tail(
        molecular_density=evidence.molecular_density,
        minimum_high_degree=14,
        retained_separation_lower_bound=0.377207476411,
        normalized_grand_response_upper=(
            majorant.normalized_grand_response_upper
        ),
        continuum_source_enclosed=source_closed,
        response_majorant_enclosed=majorant_closed,
        full_sphere_insertion_enclosed=True,
        full_sphere_generator_comparison_enclosed=False,
        fixed_mass_positivity_enclosed=True,
    )
    if inflate_lower:
        certificate = replace(
            certificate,
            nonrotational_continuum_separation_lower_bound=1.0,
        )
    if promote:
        certificate = replace(
            certificate,
            continuum_goldstone_quotient=True,
            continuum_coercivity=True,
        )
    return checker.Chapter5WLCFullSphereHighTailResult(
        source_evidence=evidence,
        source_row=SimpleNamespace(
            authoritative_source_evaluated=True,
            continuum_source_enclosed=source_closed,
            source_low_radius=evidence.source_low_radius,
            source_high_radius=evidence.source_high_radius,
        ),
        retained_response=SimpleNamespace(
            retained_separation_lower_bound=0.377207476411,
        ),
        insertion_envelope=SimpleNamespace(closed=True),
        grand_response_majorant=majorant,
        tail_certificate=certificate,
        retained_response_replayed=retained_replayed,
        source_signatures_match=signatures_match,
        source_rectangles_match=rectangles_match,
    )


def test_checker_accepts_reproducible_comparison_route_no_go(capsys):
    code = checker.main([], result_evaluator=_result)
    output = capsys.readouterr().out

    assert code == 0
    assert "comparison_route_no_go=true" in output
    assert "continuum_high_tail_enclosed=false" in output
    assert "continuum_goldstone_quotient=false" in output
    assert "continuum_coercivity=false" in output


def test_checker_fails_closed_if_source_or_retained_replay_is_open(capsys):
    for result in (
        _result(source_closed=False),
        _result(retained_replayed=False),
        _result(signatures_match=False),
        _result(rectangles_match=False),
    ):
        code = checker.main([], result_evaluator=lambda result=result: result)
        assert code == 1
    output = capsys.readouterr().out
    assert "check=failed" in output
    assert "comparison_route_no_go=true" not in output


def test_checker_fails_closed_if_response_majorant_is_open(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(majorant_closed=False),
    )
    output = capsys.readouterr().out
    assert code == 1
    assert "first_failed_gate=grand_response_majorant" in output
    assert "comparison_route_no_go=true" not in output


def test_checker_rejects_inflated_derived_lower_bound(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(inflate_lower=True),
    )
    output = capsys.readouterr().out
    assert code == 1
    assert "first_failed_gate=directed_tail_certificate" in output
    assert "comparison_route_no_go=true" not in output


def test_checker_rejects_goldstone_or_coercivity_promotion(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(promote=True),
    )
    output = capsys.readouterr().out
    assert code == 1
    assert "first_failed_gate=claim_boundary" in output
    assert "comparison_route_no_go=true" not in output
