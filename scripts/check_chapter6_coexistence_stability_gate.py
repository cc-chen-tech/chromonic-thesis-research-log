#!/usr/bin/env python3
"""Attach the finite P10/P12 C1 certificate to its coexistence source."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path

try:
    from scripts import (
        check_chapter6_spherical_wlc_axisymmetric_stability as phase_checker,
    )
    from scripts import (
        check_chapter6_wlc_arb_p246_center as center_checker,
    )
    from scripts import (
        check_chapter6_wlc_p10_p12_complete_c1 as c1_checker,
    )
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as p2468_checker,
    )
    from scripts import (
        check_chapter6_wlc_source_contraction as source_checker,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_spherical_wlc_axisymmetric_stability as phase_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p10_p12_complete_c1 as c1_checker
    import check_chapter6_wlc_p2468_depth5_artifact as p2468_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_coexistence_stability_gate import (
    Chapter6CoexistenceStabilityGate,
    evaluate_chapter6_coexistence_stability_gate,
)


@dataclass(frozen=True)
class Chapter6CoexistenceStabilityCheckerRow:
    """Execution provenance around the pure coexistence-C1 theorem ledger."""

    theorem: Chapter6CoexistenceStabilityGate
    framework_logic_closed: bool
    authoritative_source_evaluated: bool
    p2468_artifact_replayed: bool
    p10_p12_artifacts_replayed: bool
    p10_artifact_hash_verified: bool
    p12_artifact_hash_verified: bool


CHAPTER6_P10_ARTIFACT_GZIP_SHA256 = (
    "452a2a41f80edf58c11c039bab8caf04cca9af5a0f15355098150e571213e93b"
)
CHAPTER6_P10_ARTIFACT_RAW_SHA256 = (
    "4b3e3e9a108a7ee83bc173dcfc44642c13fb28376bf3c47462b58debed630147"
)
CHAPTER6_P12_ARTIFACT_GZIP_SHA256 = (
    "2a770379c0ffd1e34b2bcc5e98cbbc1c96436ce5d7e6e085c0c5964ae7190c33"
)
CHAPTER6_P12_ARTIFACT_RAW_SHA256 = (
    "624f3bf915b50bd761ed4b5df8f441b09df8385449f20db0654f8f33dbe89b04"
)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _authoritative_theorem_closed(
    row: Chapter6CoexistenceStabilityCheckerRow,
) -> bool:
    return bool(
        row.authoritative_source_evaluated
        and row.p2468_artifact_replayed
        and row.p10_p12_artifacts_replayed
        and row.p10_artifact_hash_verified
        and row.p12_artifact_hash_verified
        and row.theorem.finite_axisymmetric_zero_high_c1_gate_closed
    )


def _claim_boundary_closed(
    theorem: Chapter6CoexistenceStabilityGate,
) -> bool:
    return bool(
        not theorem.nonzero_p10_base
        and not theorem.nonzero_p12_plus_base
        and not theorem.continuum_source
        and not theorem.continuum_coercivity
        and not theorem.full_sphere
        and not theorem.global_phase_selection
        and not theorem.modal_converged_binodal
    )


def _failed_gate(
    row: Chapter6CoexistenceStabilityCheckerRow,
    *,
    expected_authoritative: bool,
) -> str | None:
    if not row.framework_logic_closed:
        return "framework"
    if not _claim_boundary_closed(row.theorem):
        return "claim_boundary"
    if expected_authoritative:
        if not (
            row.authoritative_source_evaluated
            and row.p2468_artifact_replayed
            and row.p10_p12_artifacts_replayed
        ):
            return "authoritative_replay"
        if not (
            row.p10_artifact_hash_verified
            and row.p12_artifact_hash_verified
        ):
            return "artifact_hash"
        if not row.theorem.finite_axisymmetric_zero_high_c1_gate_closed:
            return "finite_gate"
        if row.theorem.status != "chapter6_coexistence_c1_gate_closed":
            return "status"
    elif (
        row.authoritative_source_evaluated
        or row.p2468_artifact_replayed
        or row.p10_p12_artifacts_replayed
        or row.p10_artifact_hash_verified
        or row.p12_artifact_hash_verified
    ):
        return "smoke_provenance"
    return None


def _evaluate_smoke_row() -> Chapter6CoexistenceStabilityCheckerRow:
    maximum_c1 = 2098.0
    target = 2701.0
    theorem = evaluate_chapter6_coexistence_stability_gate(
        coexistence_maximum_degree=12,
        certificate_source_maximum_degree=60,
        isotropic_density=1.6,
        nematic_density=2.7,
        certificate_source_density=2.7,
        certificate_source_residual=1e-10,
        certificate_source_converged=True,
        multiplier_residual=1e-10,
        pressure_residual=-1e-10,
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
        minimum_projected_spectral_gap_lower=0.17,
    )
    return Chapter6CoexistenceStabilityCheckerRow(
        theorem=theorem,
        framework_logic_closed=True,
        authoritative_source_evaluated=False,
        p2468_artifact_replayed=False,
        p10_p12_artifacts_replayed=False,
        p10_artifact_hash_verified=False,
        p12_artifact_hash_verified=False,
    )


def _source_signature_matches(phase_state: object) -> bool:
    expected = (1.0, 0.3, 0.7, 10.0, 0.4)
    phase = (
        float(getattr(phase_state, "beta")),
        float(getattr(phase_state, "stacking_energy")),
        float(getattr(phase_state, "geometry").angular_excluded_scale),
        float(getattr(phase_state, "propagator").persistence_length),
        float(getattr(phase_state, "maier_saupe_strength")),
    )
    source = (
        1.0,
        source_checker.CHAPTER6_SOURCE_CONTRACTION_BETA_STACKING_ENERGY,
        source_checker.CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE,
        source_checker.CHAPTER6_SOURCE_CONTRACTION_PERSISTENCE_LENGTH,
        source_checker.CHAPTER6_SOURCE_CONTRACTION_MAIER_SAUPE_STRENGTH,
    )
    certificate = (
        1.0,
        center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY,
        center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE,
        source_checker.CHAPTER6_SOURCE_CONTRACTION_PERSISTENCE_LENGTH,
        center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH,
    )
    return phase == expected and source == expected and certificate == expected


def _artifact_hash_matches(
    path: str,
    *,
    expected_gzip_sha256: str,
    expected_raw_sha256: str,
) -> bool:
    payload = Path(path).read_bytes()
    raw = gzip.decompress(payload)
    return bool(
        hashlib.sha256(payload).hexdigest() == expected_gzip_sha256
        and hashlib.sha256(raw).hexdigest() == expected_raw_sha256
    )


def _evaluate_full_row() -> Chapter6CoexistenceStabilityCheckerRow:
    config = phase_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[-1]
    axisymmetric, _, coexistence = phase_checker._solve_authoritative_source(
        config
    )
    certificate_source = source_checker._authoritative_l60_root()
    p2468 = p2468_checker._evaluate_artifact_row()
    p2468_replayed = p2468_checker._failed_gate(p2468) is None
    c1 = c1_checker._evaluate_full_row()
    c1_replayed = c1_checker._failed_gate(c1) is None
    p10_hash = _artifact_hash_matches(
        c1_checker.CHAPTER6_P10_SUPPORT_HULL_ARTIFACT,
        expected_gzip_sha256=CHAPTER6_P10_ARTIFACT_GZIP_SHA256,
        expected_raw_sha256=CHAPTER6_P10_ARTIFACT_RAW_SHA256,
    )
    p12_hash = _artifact_hash_matches(
        c1_checker.CHAPTER6_P12_PLUS_ONE_HIGH_ARTIFACT,
        expected_gzip_sha256=CHAPTER6_P12_ARTIFACT_GZIP_SHA256,
        expected_raw_sha256=CHAPTER6_P12_ARTIFACT_RAW_SHA256,
    )

    isotropic_tail = float(
        coexistence.isotropic.state.population.tail_exponent
    )
    nematic_tail = float(
        coexistence.nematic.result.state.population.tail_exponent
    )
    phase_closed = bool(
        axisymmetric.converged
        and axisymmetric.transition_direction == "isotropic_to_nematic"
        and axisymmetric.result.max_abs_residual < 2e-9
        and coexistence.max_abs_residual < 5e-8
    )
    theorem = evaluate_chapter6_coexistence_stability_gate(
        coexistence_maximum_degree=config.maximum_degree,
        certificate_source_maximum_degree=int(
            certificate_source.result.state.basis.maximum_degree
        ),
        isotropic_density=float(
            coexistence.isotropic.state.target_molecular_density
        ),
        nematic_density=float(
            coexistence.nematic.result.state.target_molecular_density
        ),
        certificate_source_density=float(
            certificate_source.result.state.target_molecular_density
        ),
        certificate_source_residual=float(
            certificate_source.result.max_abs_residual
        ),
        certificate_source_converged=certificate_source.converged,
        multiplier_residual=float(coexistence.multiplier_residual),
        pressure_residual=float(coexistence.pressure_residual),
        coexistence_solver_converged=phase_closed,
        isotropic_tail_normalizable=isotropic_tail < 0.0,
        nematic_tail_normalizable=nematic_tail < 0.0,
        source_signature_matches=_source_signature_matches(
            coexistence.nematic.result.state
        ),
        p2468_artifact_integrity=p2468_replayed,
        c1_source_leaf_count=c1.source_leaf_count,
        c1_enclosed_leaf_count=c1.enclosed_leaf_count,
        c1_failed_leaf_count=c1.failed_leaf_count,
        c1_source_keys_exactly_once=c1.source_keys_exactly_once,
        c1_full_p2468_ball_enclosed=(
            c1.full_p2468_ball_zero_high_base_c1_enclosed
        ),
        maximum_complete_c1_upper=c1.maximum_complete_c1_upper,
        mixed_fourth_target=c1.mixed_fourth_target,
        minimum_target_margin_factor=c1.minimum_target_margin_factor,
        minimum_projected_spectral_gap_lower=(
            c1.minimum_projected_spectral_gap_lower
        ),
    )
    return Chapter6CoexistenceStabilityCheckerRow(
        theorem=theorem,
        framework_logic_closed=True,
        authoritative_source_evaluated=True,
        p2468_artifact_replayed=p2468_replayed,
        p10_p12_artifacts_replayed=c1_replayed,
        p10_artifact_hash_verified=p10_hash,
        p12_artifact_hash_verified=p12_hash,
    )


def _print_row(
    row: Chapter6CoexistenceStabilityCheckerRow,
    *,
    mode: str,
) -> None:
    theorem = row.theorem
    print(f"mode={mode}")
    print(f"framework_logic_closed={int(row.framework_logic_closed)}")
    print(
        "authoritative_source_evaluated="
        f"{int(row.authoritative_source_evaluated)}"
    )
    print(f"p2468_artifact_replayed={int(row.p2468_artifact_replayed)}")
    print(
        "p10_p12_artifacts_replayed="
        f"{int(row.p10_p12_artifacts_replayed)}"
    )
    print(
        "p10_artifact_hash_verified="
        f"{int(row.p10_artifact_hash_verified)}"
    )
    print(
        "p12_artifact_hash_verified="
        f"{int(row.p12_artifact_hash_verified)}"
    )
    print(f"isotropic_density={theorem.isotropic_density:.15g}")
    print(f"nematic_density={theorem.nematic_density:.15g}")
    print(
        "certificate_source_density="
        f"{theorem.certificate_source_density:.15g}"
    )
    print(f"source_density_error={theorem.source_density_error:.15g}")
    print(
        "certificate_source_residual="
        f"{theorem.certificate_source_residual:.15g}"
    )
    print(f"multiplier_residual={theorem.multiplier_residual:.15g}")
    print(f"pressure_residual={theorem.pressure_residual:.15g}")
    print(f"c1_source_leaf_count={theorem.c1_source_leaf_count}")
    print(f"c1_enclosed_leaf_count={theorem.c1_enclosed_leaf_count}")
    print(f"c1_failed_leaf_count={theorem.c1_failed_leaf_count}")
    print(
        "maximum_complete_c1_upper="
        f"{theorem.maximum_complete_c1_upper:.15g}"
    )
    print(f"mixed_fourth_target={theorem.mixed_fourth_target:.15g}")
    print(
        "minimum_target_margin_factor="
        f"{theorem.minimum_target_margin_factor:.15g}"
    )
    print(
        "minimum_projected_spectral_gap_lower="
        f"{theorem.minimum_projected_spectral_gap_lower:.15g}"
    )
    print(
        "finite_axisymmetric_zero_high_c1_gate_closed="
        f"{int(_authoritative_theorem_closed(row))}"
    )
    print(f"nonzero_p10_base={int(theorem.nonzero_p10_base)}")
    print(
        "nonzero_p12_plus_base="
        f"{int(theorem.nonzero_p12_plus_base)}"
    )
    print(f"continuum_source={int(theorem.continuum_source)}")
    print(f"continuum_coercivity={int(theorem.continuum_coercivity)}")
    print(f"full_sphere={int(theorem.full_sphere)}")
    print(f"global_phase_selection={int(theorem.global_phase_selection)}")
    print(f"modal_converged_binodal={int(theorem.modal_converged_binodal)}")


def main(
    argv: Sequence[str] | None = None,
    *,
    smoke_evaluator: Callable[
        [], Chapter6CoexistenceStabilityCheckerRow
    ] = _evaluate_smoke_row,
    full_evaluator: Callable[
        [], Chapter6CoexistenceStabilityCheckerRow
    ] = _evaluate_full_row,
) -> int:
    arguments = _arguments(argv)
    expected_authoritative = arguments.mode == "full"
    try:
        row = full_evaluator() if expected_authoritative else smoke_evaluator()
    except (
        ArithmeticError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=authoritative_source")
        print("check=failed: coexistence-C1 source evaluation did not close")
        return 1

    _print_row(row, mode=arguments.mode)
    failure = _failed_gate(
        row,
        expected_authoritative=expected_authoritative,
    )
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: coexistence-C1 gate did not close")
        return 1
    if expected_authoritative:
        print(
            "check=passed: authoritative finite coexistence-C1 gate closed"
        )
    else:
        print("check=passed: framework smoke only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
