#!/usr/bin/env python3
"""Combine exact P10 and P12+ one-high bounds on matching P2468 leaves."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from chromonic.chapter6_wlc_source_contract import (
    chapter6_wlc_c1_provenance_fingerprint,
    chapter6_wlc_c1_single_source_certified,
    chapter6_wlc_c1_source_state_fingerprint,
    chapter6_wlc_ordered_source_contract_fingerprint,
    load_chapter6_wlc_c1_provenance_manifest,
)

try:
    from scripts import check_chapter6_wlc_p10_support_hull_cover as p10_checker
    from scripts import (
        check_chapter6_wlc_p12_plus_one_high_cover as p12_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_support_hull_cover as p10_checker
    import check_chapter6_wlc_p12_plus_one_high_cover as p12_checker


_ROOT = Path(__file__).resolve().parents[1]
CHAPTER6_P10_SUPPORT_HULL_ARTIFACT = str(
    _ROOT
    / "data"
    / "processed"
    / "chapter6-p10-support-hull"
    / "chapter6_p10_support_hull_cover_v1.jsonl.gz"
)
CHAPTER6_P12_PLUS_ONE_HIGH_ARTIFACT = str(
    _ROOT
    / "data"
    / "processed"
    / "chapter6-p12-plus-one-high"
    / "chapter6_p12_plus_one_high_cover_v2.jsonl.gz"
)
CHAPTER6_P10_SUPPORT_HULL_RAW_SHA256 = (
    "4b3e3e9a108a7ee83bc173dcfc44642c13fb28376bf3c47462b58debed630147"
)
CHAPTER6_P10_SUPPORT_HULL_GZIP_SHA256 = (
    "452a2a41f80edf58c11c039bab8caf04cca9af5a0f15355098150e571213e93b"
)
CHAPTER6_P12_PLUS_ONE_HIGH_RAW_SHA256 = (
    "624f3bf915b50bd761ed4b5df8f441b09df8385449f20db0654f8f33dbe89b04"
)
CHAPTER6_P12_PLUS_ONE_HIGH_GZIP_SHA256 = (
    "2a770379c0ffd1e34b2bcc5e98cbbc1c96436ce5d7e6e085c0c5964ae7190c33"
)


@dataclass(frozen=True)
class Chapter6WLCP10P12CompleteC1Row:
    source_contract_fingerprint: str
    source_state_fingerprint: str
    p10_p12_source_maximum_degree: int
    p10_p12_source_state_recorded: bool
    single_source_operator_certified: bool
    provenance_manifest_verified: bool
    coordinate_normalization: str
    source_energy_radius: float
    p10_raw_sha256: str
    p10_gzip_sha256: str
    p12_raw_sha256: str
    p12_gzip_sha256: str
    source_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    maximum_complete_p10_upper: float
    maximum_complete_p12_plus_upper: float
    maximum_complete_c1_upper: float
    maximum_complete_c1_leaf_id: str
    mixed_fourth_target: float
    minimum_target_margin_factor: float
    minimum_projected_spectral_gap_lower: float
    authoritative_source_evaluated: bool
    source_keys_exactly_once: bool
    every_zero_high_base_c1_leaf_enclosed: bool
    mixed_source_diagnostic: bool
    full_p2468_ball_zero_high_base_c1_enclosed: bool
    nonzero_p10_base_enclosed: bool
    nonzero_p12_plus_base_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    full_sphere_enclosed: bool
    status: str


def _outward_l2(left: float, right: float) -> float:
    squares = (
        math.nextafter(left * left, math.inf),
        math.nextafter(right * right, math.inf),
    )
    total = math.nextafter(math.fsum(squares), math.inf)
    return math.nextafter(math.sqrt(total), math.inf)


def _records_by_key(
    source_tasks: Sequence[
        tuple[str, int, tuple[tuple[float, float], ...]]
    ],
    records: Iterable[dict[str, Any]],
    *,
    key_of: Callable[[tuple[tuple[float, float], ...]], str],
    matches: Callable[
        [
            dict[str, Any],
            tuple[str, int, tuple[tuple[float, float], ...]],
        ],
        bool,
    ],
) -> dict[str, dict[str, Any]]:
    expected = {key_of(task[2]): task for task in source_tasks}
    if len(expected) != len(source_tasks):
        raise ValueError("duplicate source task")
    accepted: dict[str, dict[str, Any]] = {}
    for record in records:
        key = record.get("bounds_key")
        task = expected.get(key) if isinstance(key, str) else None
        if task is None:
            raise ValueError("extra record")
        if not matches(record, task):
            raise ValueError("invalid record")
        if key in accepted:
            raise ValueError("duplicate record")
        accepted[key] = record
    if set(accepted) != set(expected):
        raise ValueError("missing record")
    return accepted


def _combine_records(
    source_tasks: Sequence[
        tuple[str, int, tuple[tuple[float, float], ...]]
    ],
    *,
    p10_records: Iterable[dict[str, Any]],
    p12_records: Iterable[dict[str, Any]],
    authoritative: bool,
) -> Chapter6WLCP10P12CompleteC1Row:
    manifest = load_chapter6_wlc_c1_provenance_manifest()
    if not source_tasks:
        raise ValueError("source tasks must be nonempty")
    p10_by_key = _records_by_key(
        source_tasks,
        p10_records,
        key_of=p10_checker._bounds_key,
        matches=p10_checker.record_matches_task,
    )
    p12_by_key = _records_by_key(
        source_tasks,
        p12_records,
        key_of=p12_checker._bounds_key,
        matches=p12_checker.record_matches_task,
    )

    diagnostics = []
    for task in source_tasks:
        leaf_id, _, bounds = task
        key = p10_checker._bounds_key(bounds)
        p10_record = p10_by_key[key]
        p12_record = p12_by_key[key]
        p10_target = float(p10_record["mixed_fourth_target"])
        p12_target = float(p12_record["mixed_fourth_target"])
        if p10_target != p12_target:
            raise ValueError("mixed fourth targets do not match")
        p10_upper = float(p10_record["complete_p10_frobenius_upper"])
        p12_upper = float(p12_record["complete_frobenius_upper"])
        complete = _outward_l2(p10_upper, p12_upper)
        gap = min(
            float(p10_record["projected_spectral_gap_lower"]),
            float(p12_record["projected_spectral_gap_lower"]),
        )
        diagnostics.append(
            {
                "leaf_id": leaf_id,
                "p10_upper": p10_upper,
                "p12_upper": p12_upper,
                "complete": complete,
                "target": p10_target,
                "margin": p10_target / complete,
                "gap": gap,
                "enclosed": complete < p10_target and gap > 0.0,
            }
        )

    maximum = max(diagnostics, key=lambda item: item["complete"])
    enclosed_count = sum(bool(item["enclosed"]) for item in diagnostics)
    every_leaf = enclosed_count == len(source_tasks)
    single_source = chapter6_wlc_c1_single_source_certified()
    component_sources = manifest["component_source_contract"]
    p10_maximum = int(
        component_sources["p10_support_hull"][
            "angular_basis_maximum_degree"
        ]
    )
    p12_maximum = int(
        component_sources["p12_plus_one_high"][
            "angular_basis_maximum_degree"
        ]
    )
    if p10_maximum != p12_maximum:
        raise RuntimeError("P10 and P12 source truncations do not match")
    p10_p12_source_recorded = bool(
        component_sources["p10_support_hull"][
            "source_state_recorded_in_artifact"
        ]
        and component_sources["p12_plus_one_high"][
            "source_state_recorded_in_artifact"
        ]
    )
    mixed_source_diagnostic = bool(
        authoritative
        and len(source_tasks) == 478
        and every_leaf
        and not single_source
    )
    full_ball = bool(
        authoritative
        and len(source_tasks) == 478
        and every_leaf
        and single_source
    )
    return Chapter6WLCP10P12CompleteC1Row(
        source_contract_fingerprint=(
            chapter6_wlc_c1_provenance_fingerprint()
        ),
        source_state_fingerprint=chapter6_wlc_c1_source_state_fingerprint(),
        p10_p12_source_maximum_degree=p10_maximum,
        p10_p12_source_state_recorded=p10_p12_source_recorded,
        single_source_operator_certified=single_source,
        provenance_manifest_verified=True,
        coordinate_normalization=str(
            manifest["coordinate_contract"]["coordinate_normalization"]
        ),
        source_energy_radius=float.fromhex(
            manifest["artifact_contracts"]["p2468_source_cover"][
                "energy_radius_hex"
            ]
        ),
        p10_raw_sha256=CHAPTER6_P10_SUPPORT_HULL_RAW_SHA256,
        p10_gzip_sha256=CHAPTER6_P10_SUPPORT_HULL_GZIP_SHA256,
        p12_raw_sha256=CHAPTER6_P12_PLUS_ONE_HIGH_RAW_SHA256,
        p12_gzip_sha256=CHAPTER6_P12_PLUS_ONE_HIGH_GZIP_SHA256,
        source_leaf_count=len(source_tasks),
        enclosed_leaf_count=enclosed_count,
        failed_leaf_count=len(source_tasks) - enclosed_count,
        maximum_complete_p10_upper=max(
            float(item["p10_upper"]) for item in diagnostics
        ),
        maximum_complete_p12_plus_upper=max(
            float(item["p12_upper"]) for item in diagnostics
        ),
        maximum_complete_c1_upper=float(maximum["complete"]),
        maximum_complete_c1_leaf_id=str(maximum["leaf_id"]),
        mixed_fourth_target=min(
            float(item["target"]) for item in diagnostics
        ),
        minimum_target_margin_factor=min(
            float(item["margin"]) for item in diagnostics
        ),
        minimum_projected_spectral_gap_lower=min(
            float(item["gap"]) for item in diagnostics
        ),
        authoritative_source_evaluated=bool(authoritative and single_source),
        source_keys_exactly_once=True,
        every_zero_high_base_c1_leaf_enclosed=every_leaf,
        mixed_source_diagnostic=mixed_source_diagnostic,
        full_p2468_ball_zero_high_base_c1_enclosed=full_ball,
        nonzero_p10_base_enclosed=False,
        nonzero_p12_plus_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status=(
            "chapter6_p10_p12_complete_c1_closed"
            if full_ball
            else (
                "chapter6_p10_p12_complete_c1_mixed_source_open"
                if mixed_source_diagnostic
                else "chapter6_p10_p12_complete_c1_partial"
            )
        ),
    )


def _read_records(path: Path) -> tuple[dict[str, Any], ...]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", encoding="utf-8") as stream:
        return tuple(json.loads(line) for line in stream if line.strip())


def _evaluate_full_row(
    *,
    p10_artifact_path: str = CHAPTER6_P10_SUPPORT_HULL_ARTIFACT,
    p12_artifact_path: str = CHAPTER6_P12_PLUS_ONE_HIGH_ARTIFACT,
) -> Chapter6WLCP10P12CompleteC1Row:
    source_tasks, source_closed = p10_checker._verified_source_tasks(
        p10_checker.CHAPTER6_P10_SUPPORT_HULL_COVER_DEFAULT_ARTIFACT
    )
    if not source_closed:
        raise RuntimeError("the authoritative depth-5 source is not closed")
    for path, expected_raw, expected_gzip in (
        (
            Path(p10_artifact_path),
            CHAPTER6_P10_SUPPORT_HULL_RAW_SHA256,
            CHAPTER6_P10_SUPPORT_HULL_GZIP_SHA256,
        ),
        (
            Path(p12_artifact_path),
            CHAPTER6_P12_PLUS_ONE_HIGH_RAW_SHA256,
            CHAPTER6_P12_PLUS_ONE_HIGH_GZIP_SHA256,
        ),
    ):
        compressed = path.read_bytes()
        raw = gzip.decompress(compressed)
        if (
            hashlib.sha256(raw).hexdigest() != expected_raw
            or hashlib.sha256(compressed).hexdigest() != expected_gzip
        ):
            raise ValueError("immutable C1 artifact hash mismatch")
    return _combine_records(
        source_tasks,
        p10_records=_read_records(Path(p10_artifact_path)),
        p12_records=_read_records(Path(p12_artifact_path)),
        authoritative=True,
    )


def _failed_gate(row: Chapter6WLCP10P12CompleteC1Row) -> str | None:
    if not (
        row.source_contract_fingerprint
        == chapter6_wlc_ordered_source_contract_fingerprint()
        and row.source_state_fingerprint
        == chapter6_wlc_c1_source_state_fingerprint()
        and row.p10_p12_source_maximum_degree == 120
        and not row.p10_p12_source_state_recorded
        and not row.single_source_operator_certified
        and row.provenance_manifest_verified
        and row.coordinate_normalization
        == "interaction-energy-whitened-v1"
        and row.source_energy_radius > 0.0
        and row.p10_raw_sha256 == CHAPTER6_P10_SUPPORT_HULL_RAW_SHA256
        and row.p10_gzip_sha256 == CHAPTER6_P10_SUPPORT_HULL_GZIP_SHA256
        and row.p12_raw_sha256 == CHAPTER6_P12_PLUS_ONE_HIGH_RAW_SHA256
        and row.p12_gzip_sha256 == CHAPTER6_P12_PLUS_ONE_HIGH_GZIP_SHA256
        and not row.authoritative_source_evaluated
        and row.source_leaf_count == 478
        and row.enclosed_leaf_count == 478
        and row.failed_leaf_count == 0
        and row.source_keys_exactly_once
    ):
        return "cover"
    diagnostics = (
        row.maximum_complete_p10_upper,
        row.maximum_complete_p12_plus_upper,
        row.maximum_complete_c1_upper,
        row.mixed_fourth_target,
        row.minimum_target_margin_factor,
        row.minimum_projected_spectral_gap_lower,
    )
    if not (
        all(math.isfinite(value) and value > 0.0 for value in diagnostics)
        and row.maximum_complete_c1_upper < row.mixed_fourth_target
        and row.minimum_target_margin_factor
        == row.mixed_fourth_target / row.maximum_complete_c1_upper
        and row.minimum_target_margin_factor > 1.0
        and row.every_zero_high_base_c1_leaf_enclosed
        and row.mixed_source_diagnostic
        and not row.full_p2468_ball_zero_high_base_c1_enclosed
        and row.status
        == "chapter6_p10_p12_complete_c1_mixed_source_open"
    ):
        return "c1_budget"
    if not (
        not row.nonzero_p10_base_enclosed
        and not row.nonzero_p12_plus_base_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and not row.full_sphere_enclosed
    ):
        return "claim_boundary"
    return None


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--p10-artifact",
        default=CHAPTER6_P10_SUPPORT_HULL_ARTIFACT,
    )
    parser.add_argument(
        "--p12-artifact",
        default=CHAPTER6_P12_PLUS_ONE_HIGH_ARTIFACT,
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter6WLCP10P12CompleteC1Row] | None = None,
) -> int:
    arguments = _arguments(argv)
    row = (
        evaluator()
        if evaluator is not None
        else _evaluate_full_row(
            p10_artifact_path=arguments.p10_artifact,
            p12_artifact_path=arguments.p12_artifact,
        )
    )
    failure = _failed_gate(row)
    print(
        "source_contract_fingerprint="
        f"{row.source_contract_fingerprint}"
    )
    print(f"source_state_fingerprint={row.source_state_fingerprint}")
    print(
        "p10_p12_source_maximum_degree="
        f"{row.p10_p12_source_maximum_degree}"
    )
    print(
        "p10_p12_source_state_recorded="
        f"{int(row.p10_p12_source_state_recorded)}"
    )
    print(
        "single_source_operator_certified="
        f"{int(row.single_source_operator_certified)}"
    )
    print(
        "provenance_manifest_verified="
        f"{int(row.provenance_manifest_verified)}"
    )
    print(f"coordinate_normalization={row.coordinate_normalization}")
    print(f"source_energy_radius={row.source_energy_radius:.15g}")
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"enclosed_leaf_count={row.enclosed_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(f"maximum_complete_p10_upper={row.maximum_complete_p10_upper:.15g}")
    print(
        "maximum_complete_p12_plus_upper="
        f"{row.maximum_complete_p12_plus_upper:.15g}"
    )
    print(f"maximum_complete_c1_upper={row.maximum_complete_c1_upper:.15g}")
    print(f"maximum_complete_c1_leaf_id={row.maximum_complete_c1_leaf_id}")
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(
        "minimum_target_margin_factor="
        f"{row.minimum_target_margin_factor:.15g}"
    )
    print(
        "minimum_projected_spectral_gap_lower="
        f"{row.minimum_projected_spectral_gap_lower:.15g}"
    )
    print(
        "full_p2468_ball_zero_high_base_c1_enclosed="
        f"{int(row.full_p2468_ball_zero_high_base_c1_enclosed)}"
    )
    print(f"mixed_source_diagnostic={int(row.mixed_source_diagnostic)}")
    print(f"nonzero_p10_base_enclosed={int(row.nonzero_p10_base_enclosed)}")
    print(
        "nonzero_p12_plus_base_enclosed="
        f"{int(row.nonzero_p12_plus_base_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere_enclosed={int(row.full_sphere_enclosed)}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: P10+P12 provenance audit is inconsistent")
        return 1
    print(
        "check=passed: P10+P12 artifacts replayed as a mixed-source "
        "diagnostic; single-source C1 remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
