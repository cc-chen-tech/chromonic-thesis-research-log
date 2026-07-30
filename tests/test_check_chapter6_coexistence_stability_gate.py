from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from chromonic.chapter6_coexistence_stability_gate import (
    evaluate_chapter6_coexistence_stability_gate,
)
from scripts import check_chapter6_coexistence_stability_gate as checker


def _theorem():
    maximum_c1 = 2098.76995175086
    target = 2701.73608171408
    return evaluate_chapter6_coexistence_stability_gate(
        coexistence_maximum_degree=12,
        certificate_source_maximum_degree=60,
        isotropic_density=1.62546316,
        nematic_density=2.74598459,
        certificate_source_density=2.74598459,
        certificate_source_residual=2e-11,
        certificate_source_converged=True,
        multiplier_residual=2e-10,
        pressure_residual=-3e-10,
        coexistence_solver_converged=True,
        isotropic_tail_normalizable=True,
        nematic_tail_normalizable=True,
        source_signature_matches=True,
        p2468_artifact_integrity=True,
        c1_source_leaf_count=478,
        c1_enclosed_leaf_count=478,
        c1_failed_leaf_count=0,
        c1_source_keys_exactly_once=True,
        c1_full_p2468_ball_enclosed=True,
        maximum_complete_c1_upper=maximum_c1,
        mixed_fourth_target=target,
        minimum_target_margin_factor=target / maximum_c1,
        minimum_projected_spectral_gap_lower=0.176772956602084,
    )


def _checker_row(*, authoritative=True):
    return checker.Chapter6CoexistenceStabilityCheckerRow(
        theorem=_theorem(),
        framework_logic_closed=True,
        authoritative_source_evaluated=authoritative,
        p2468_artifact_replayed=authoritative,
        p10_p12_artifacts_replayed=authoritative,
        p10_artifact_hash_verified=authoritative,
        p12_artifact_hash_verified=authoritative,
    )


def test_full_checker_row_closes_only_authoritative_theorem():
    row = _checker_row()

    assert checker._failed_gate(row, expected_authoritative=True) is None
    assert checker._authoritative_theorem_closed(row)

    smoke = _checker_row(authoritative=False)
    assert checker._failed_gate(smoke, expected_authoritative=False) is None
    assert not checker._authoritative_theorem_closed(smoke)


def test_full_checker_rejects_missing_replay_or_open_theorem():
    assert checker._failed_gate(
        replace(_checker_row(), p2468_artifact_replayed=False),
        expected_authoritative=True,
    ) == "authoritative_replay"
    assert checker._failed_gate(
        replace(_checker_row(), p10_artifact_hash_verified=False),
        expected_authoritative=True,
    ) == "artifact_hash"

    open_theorem = replace(
        _theorem(),
        finite_axisymmetric_zero_high_c1_gate_closed=False,
        status="chapter6_coexistence_c1_gate_open",
    )
    assert checker._failed_gate(
        replace(_checker_row(), theorem=open_theorem),
        expected_authoritative=True,
    ) == "finite_gate"


def test_checker_rejects_any_broader_claim_promotion():
    promoted = replace(_theorem(), continuum_source=True)
    row = replace(_checker_row(), theorem=promoted)

    assert checker._failed_gate(
        row,
        expected_authoritative=True,
    ) == "claim_boundary"


def test_frozen_p10_p12_artifact_hashes_match():
    assert checker._artifact_hash_matches(
        checker.c1_checker.CHAPTER6_P10_SUPPORT_HULL_ARTIFACT,
        expected_gzip_sha256=checker.CHAPTER6_P10_ARTIFACT_GZIP_SHA256,
        expected_raw_sha256=checker.CHAPTER6_P10_ARTIFACT_RAW_SHA256,
    )
    assert checker._artifact_hash_matches(
        checker.c1_checker.CHAPTER6_P12_PLUS_ONE_HIGH_ARTIFACT,
        expected_gzip_sha256=checker.CHAPTER6_P12_ARTIFACT_GZIP_SHA256,
        expected_raw_sha256=checker.CHAPTER6_P12_ARTIFACT_RAW_SHA256,
    )


def test_source_signature_reads_the_actual_phase_state():
    state = SimpleNamespace(
        beta=1.0,
        stacking_energy=0.3,
        geometry=SimpleNamespace(angular_excluded_scale=0.7),
        propagator=SimpleNamespace(persistence_length=10.0),
        maier_saupe_strength=0.4,
    )

    assert checker._source_signature_matches(state)
    assert not checker._source_signature_matches(
        SimpleNamespace(
            **{
                **state.__dict__,
                "stacking_energy": 0.31,
            }
        )
    )


def test_smoke_cli_is_explicitly_non_authoritative():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(
                root
                / "scripts"
                / "check_chapter6_coexistence_stability_gate.py"
            ),
            "--mode",
            "smoke",
        ],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": f"{root / 'src'}:{root}",
        },
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "framework_logic_closed=1" in result.stdout
    assert "authoritative_source_evaluated=0" in result.stdout
    assert "p10_artifact_hash_verified=0" in result.stdout
    assert "p12_artifact_hash_verified=0" in result.stdout
    assert (
        "finite_axisymmetric_zero_high_c1_gate_closed=0"
        in result.stdout
    )
    assert "continuum_source=0" in result.stdout
    assert "full_sphere=0" in result.stdout
    assert "check=passed: framework smoke only" in result.stdout
