from __future__ import annotations

import contextlib
from dataclasses import replace
import io

from scripts import check_chapter5_wlc_p14_p16_distinct_center as checker


def test_smoke_checker_closes_only_the_p14_p16_distinct_center_sector():
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        code = checker.main(["--mode", "smoke"])

    output = stream.getvalue()
    assert code == 0
    assert "completed_directions=21/21" in output
    assert "every_direction_jet_closed=true" in output
    assert "distinct_high_frobenius_upper=0.00105655403035" in output
    assert "distinct_high_sector_certified=true" in output
    assert "only_p14_p16_pair_enclosed=true" in output
    assert "uniform_all_degree_comparison=false" in output
    assert "full_p2468_ball_enclosed=false" in output
    assert "continuum_source_enclosed=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed" in output


def test_checker_fails_closed_when_any_production_jet_is_open():
    row = replace(
        checker._smoke_row(),
        every_direction_jet_closed=False,
        distinct_high_sector_certified=False,
    )

    assert checker.failed_gate(row) == "production_certificate"


def test_checker_rejects_a_stronger_uniform_degree_claim():
    row = replace(
        checker._smoke_row(),
        uniform_all_degree_comparison=True,
    )

    assert checker.failed_gate(row) == "claim_boundary"


def test_checker_rejects_a_bound_above_its_locked_target():
    row = replace(
        checker._smoke_row(),
        distinct_high_frobenius_upper=50.0,
    )

    assert checker.failed_gate(row) == "target"


def test_checker_rejects_an_incomplete_multiplicity_ledger():
    row = replace(
        checker._smoke_row(),
        high_power_pair_frobenius_upper=(
            checker._smoke_row().high_power_pair_frobenius_upper[:-1]
        ),
    )

    assert checker.failed_gate(row) == "production_certificate"


def test_frozen_distinct_high_gaunts_replay_generation_signature():
    source = checker.runner._load_source_cache(checker.SOURCE_CACHE)
    first_gaunt, second_gaunt = checker._load_bundle_gaunts()
    first_weight = float(
        -2.0
        * source.molecular_density
        * checker.onsager_legendre_eigenvalue(checker.FIRST_HIGH_DEGREE)
    )
    second_weight = float(
        -2.0
        * source.molecular_density
        * checker.onsager_legendre_eigenvalue(checker.SECOND_HIGH_DEGREE)
    )

    signature = checker.runner._source_signature_for_high_degrees(
        source,
        first_gaunt,
        first_weight,
        second_gaunt,
        second_weight,
        first_high_degree=checker.FIRST_HIGH_DEGREE,
        second_high_degree=checker.SECOND_HIGH_DEGREE,
    )

    assert signature == checker._bundle_artifact_source_signature(
        "distinct_p14_p16_l400_exact_infinite"
    )
