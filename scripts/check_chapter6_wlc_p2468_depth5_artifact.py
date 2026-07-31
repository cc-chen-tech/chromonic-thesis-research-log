#!/usr/bin/env python3
"""Verify the completed remote Chapter 6 P2468 depth-5 evidence bundle."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path

try:
    from scripts import check_chapter6_wlc_arb_p2468_ball as cover_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_ball as cover_checker


CHAPTER6_DEPTH5_DIRECTORY = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "chapter6-p2468-depth5"
)
CHAPTER6_DEPTH5_CHECKPOINT = (
    CHAPTER6_DEPTH5_DIRECTORY
    / "chapter6_p2468_ball_multiplier_v2_checkpoint.jsonl.gz"
)
CHAPTER6_DEPTH5_LOG = (
    CHAPTER6_DEPTH5_DIRECTORY
    / "chapter6_p2468_ball_multiplier_v2_depth5.log"
)
CHAPTER6_DEPTH5_COMPRESSED_SHA256 = (
    "2229027821602c2ef265b705ad143ea334455451f1e22300241957d64be9d42b"
)
CHAPTER6_DEPTH5_UNCOMPRESSED_SHA256 = (
    "716623da8c9c136e720820eb3adb72686b057094221ec2aeca07222c91395f19"
)
CHAPTER6_DEPTH5_LOG_SHA256 = (
    "74834448d5d3d7949e09d2b832bcec80ab7d885458e6c2d5dfc07df0d0d8ac60"
)
CHAPTER6_DEPTH5_CERTIFICATE_ID = (
    "chapter6-p2468-cell-v2-prefix120-multiplier"
)
CHAPTER6_DEPTH5_ENERGY_RADIUS = 0.012319963762320953


@dataclass(frozen=True)
class Chapter6WLCP2468Depth5ArtifactRow:
    checkpoint_line_count: int
    unique_bounds_count: int
    retained_leaf_count: int
    enclosed_cell_count: int
    failed_leaf_count: int
    maximum_depth: int
    maximum_total_frobenius_upper: float
    maximum_mixed_p8_frobenius_upper: float
    mixed_fourth_tensor_target: float
    mixed_target_margin_factor: float
    maximum_quadratic_tensor_eigenvalue: float
    quadratic_tensor_ceiling: float
    quadratic_tensor_margin_factor: float
    maximum_multiplier_derivative_frobenius_upper: tuple[
        float,
        float,
        float,
        float,
    ]
    transported_reduced_multiplier_derivative_bounds: tuple[
        float,
        float,
        float,
    ]
    uniform_nondecaying_fourth_subtotal: float
    uniform_remaining_transverse_allowance: float
    checkpoint_sha256_verified: bool
    uncompressed_sha256_verified: bool
    log_sha256_verified: bool
    every_checkpoint_record_closed: bool
    remote_depth5_summary_closed: bool
    current_transport_gate_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    return parser.parse_args(argv)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _summary_values(log_text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if "=" not in line or line.startswith("cell_progress="):
            continue
        key, value = line.split("=", 1)
        if key in values:
            raise RuntimeError(f"duplicate summary key: {key}")
        values[key] = value
    return values


def _float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(entry) for entry in value.split(","))


def _evaluate_artifact_row() -> Chapter6WLCP2468Depth5ArtifactRow:
    compressed = CHAPTER6_DEPTH5_CHECKPOINT.read_bytes()
    log_payload = CHAPTER6_DEPTH5_LOG.read_bytes()
    uncompressed = gzip.decompress(compressed)
    records = tuple(
        json.loads(line)
        for line in uncompressed.decode("utf-8").splitlines()
        if line.strip()
    )
    log_text = log_payload.decode("utf-8")
    summary = _summary_values(log_text)
    bounds_keys = tuple(str(record.get("bounds_key", "")) for record in records)
    every_record = bool(
        len(records) == 547
        and len(set(bounds_keys)) == len(records)
        and all(
            record.get("certificate_id") == CHAPTER6_DEPTH5_CERTIFICATE_ID
            and record.get("ok") is True
            and record.get("closed") is True
            and record.get("aggregate_length_tail_enclosed") is True
            and record.get("multiplier_derivative_tensors_enclosed") is True
            for record in records
        )
    )

    multiplier_bounds = _float_tuple(
        summary["maximum_multiplier_derivative_frobenius_upper"]
    )
    if len(multiplier_bounds) != 4:
        raise RuntimeError("remote multiplier summary must have four orders")
    target = float(summary["mixed_fourth_tensor_target"])
    transported, reduction = cover_checker._uniform_fixed_mass_reduction(
        maximum_multiplier_derivative_frobenius_upper=multiplier_bounds,
        energy_radius=CHAPTER6_DEPTH5_ENERGY_RADIUS,
        mixed_fourth_response_target=target,
    )
    transport_closed = bool(
        reduction.exact_one_high_product_rule_closed
        and reduction.conditional_budget_positive
        and reduction.remaining_transverse_allowance > 0.0
    )
    remote_closed = bool(
        int(summary["failed_leaf_count"]) == 0
        and summary.get("cover_ledger_closed") == "1"
        and summary.get("every_retained_leaf_enclosed") == "1"
        and summary.get("aggregate_length_tail_enclosed") == "1"
        and summary.get("mixed_p8_ball_budget_positive") == "1"
        and summary.get("correlated_tensor_budget_positive") == "1"
        and summary.get("p2468_ball_tensor_tube_enclosed") == "1"
        and summary.get("check")
        == "passed: complete Chapter 6 P2468 ball tube is enclosed"
    )
    return Chapter6WLCP2468Depth5ArtifactRow(
        checkpoint_line_count=len(records),
        unique_bounds_count=len(set(bounds_keys)),
        retained_leaf_count=int(summary["retained_leaf_count"]),
        enclosed_cell_count=int(summary["enclosed_cell_count"]),
        failed_leaf_count=int(summary["failed_leaf_count"]),
        maximum_depth=int(summary["maximum_depth"]),
        maximum_total_frobenius_upper=float(
            summary["maximum_total_frobenius_upper"]
        ),
        maximum_mixed_p8_frobenius_upper=float(
            summary["maximum_mixed_p8_frobenius_upper"]
        ),
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=float(
            summary["mixed_target_margin_factor"]
        ),
        maximum_quadratic_tensor_eigenvalue=float(
            summary["maximum_quadratic_tensor_eigenvalue"]
        ),
        quadratic_tensor_ceiling=float(summary["quadratic_tensor_ceiling"]),
        quadratic_tensor_margin_factor=float(
            summary["quadratic_tensor_margin_factor"]
        ),
        maximum_multiplier_derivative_frobenius_upper=(
            multiplier_bounds  # type: ignore[arg-type]
        ),
        transported_reduced_multiplier_derivative_bounds=transported,
        uniform_nondecaying_fourth_subtotal=reduction.total_fourth_bound,
        uniform_remaining_transverse_allowance=(
            reduction.remaining_transverse_allowance
        ),
        checkpoint_sha256_verified=(
            _sha256(compressed) == CHAPTER6_DEPTH5_COMPRESSED_SHA256
        ),
        uncompressed_sha256_verified=(
            _sha256(uncompressed) == CHAPTER6_DEPTH5_UNCOMPRESSED_SHA256
        ),
        log_sha256_verified=(
            _sha256(log_payload) == CHAPTER6_DEPTH5_LOG_SHA256
        ),
        every_checkpoint_record_closed=every_record,
        remote_depth5_summary_closed=remote_closed,
        current_transport_gate_enclosed=transport_closed,
        p2468_ball_tensor_tube_enclosed=remote_closed,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "closed"
            if every_record and remote_closed and transport_closed
            else "open"
        ),
    )


def _failed_gate(row: Chapter6WLCP2468Depth5ArtifactRow) -> str | None:
    finite = (
        row.maximum_total_frobenius_upper,
        row.maximum_mixed_p8_frobenius_upper,
        row.mixed_fourth_tensor_target,
        row.mixed_target_margin_factor,
        row.maximum_quadratic_tensor_eigenvalue,
        row.quadratic_tensor_ceiling,
        row.quadratic_tensor_margin_factor,
        row.uniform_nondecaying_fourth_subtotal,
        row.uniform_remaining_transverse_allowance,
        *row.maximum_multiplier_derivative_frobenius_upper,
        *row.transported_reduced_multiplier_derivative_bounds,
    )
    if not (
        row.checkpoint_line_count == 547
        and row.unique_bounds_count == 547
        and row.retained_leaf_count == 478
        and row.enclosed_cell_count == 478
        and row.failed_leaf_count == 0
        and row.maximum_depth == 5
        and all(math.isfinite(value) and value > 0.0 for value in finite)
    ):
        return "artifact"
    if not (
        row.checkpoint_sha256_verified
        and row.uncompressed_sha256_verified
        and row.log_sha256_verified
        and row.every_checkpoint_record_closed
        and row.remote_depth5_summary_closed
    ):
        return "integrity"
    if not (
        row.maximum_mixed_p8_frobenius_upper
        < row.mixed_fourth_tensor_target
        and row.maximum_quadratic_tensor_eigenvalue
        < row.quadratic_tensor_ceiling
        and row.mixed_target_margin_factor > 1.0
        and row.quadratic_tensor_margin_factor > 1.0
        and row.uniform_nondecaying_fourth_subtotal
        < row.mixed_fourth_tensor_target
        and row.uniform_remaining_transverse_allowance > 0.0
        and row.current_transport_gate_enclosed
        and row.p2468_ball_tensor_tube_enclosed
        and row.status == "closed"
    ):
        return "cover"
    if not (
        not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    _arguments(argv)
    row = _evaluate_artifact_row()
    failure = _failed_gate(row)
    print(f"checkpoint_line_count={row.checkpoint_line_count}")
    print(f"unique_bounds_count={row.unique_bounds_count}")
    print(f"retained_leaf_count={row.retained_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(
        "maximum_total_frobenius_upper="
        f"{row.maximum_total_frobenius_upper:.15g}"
    )
    print(
        "checkpoint_sha256_verified="
        f"{int(row.checkpoint_sha256_verified)}"
    )
    print(
        "uncompressed_sha256_verified="
        f"{int(row.uncompressed_sha256_verified)}"
    )
    print(f"log_sha256_verified={int(row.log_sha256_verified)}")
    print(
        "uniform_nondecaying_fourth_subtotal="
        f"{row.uniform_nondecaying_fourth_subtotal:.15g}"
    )
    print(
        "uniform_remaining_transverse_allowance="
        f"{row.uniform_remaining_transverse_allowance:.15g}"
    )
    print(
        "current_transport_gate_enclosed="
        f"{int(row.current_transport_gate_enclosed)}"
    )
    print(
        "p2468_ball_tensor_tube_enclosed="
        f"{int(row.p2468_ball_tensor_tube_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: Chapter 6 P2468 depth-5 artifact verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
