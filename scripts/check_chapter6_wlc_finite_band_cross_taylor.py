#!/usr/bin/env python3
"""Build and replay the finite-band low-high Taylor cross certificate."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import gzip
import json
import math
import os
from pathlib import Path
import time
from typing import Any

try:
    from scripts import (
        check_chapter6_wlc_finite_band_source_response as source_checker,
    )
    from scripts import (
        check_chapter6_wlc_l60_l200_low_tensor_transport
        as transport_checker,
    )
    from scripts import check_chapter6_wlc_p10_p12_complete_c1 as c1_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_finite_band_source_response as source_checker
    import check_chapter6_wlc_l60_l200_low_tensor_transport as transport_checker
    import check_chapter6_wlc_p10_p12_complete_c1 as c1_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _outward_float_upper,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
    evaluate_chapter6_arb_symmetric_quadratic_tensor_nd,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_first_response,
    evaluate_chapter6_arb_correlated_one_high_second_response,
)
from chromonic.chapter6_wlc_finite_band_cross_taylor import (
    CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
    Chapter6WLCFiniteBandCrossTaylor,
    evaluate_chapter6_wlc_finite_band_cross_taylor,
)
from chromonic.chapter6_wlc_finite_band_direction_hull import (
    evaluate_chapter6_arb_finite_band_energy_direction_hull,
)


_ROOT = Path(__file__).resolve().parents[1]
CHAPTER6_FINITE_BAND_TAYLOR_ID = (
    "chapter6-finite-band-cross-taylor-v2-l200-center-and-small-box"
)
CHAPTER6_FINITE_BAND_TAYLOR_CHECKPOINT = str(
    _ROOT / "tmp" / "chapter6_finite_band_cross_taylor_v2.jsonl"
)
CHAPTER6_FINITE_BAND_TAYLOR_ARTIFACT = str(
    _ROOT
    / "data"
    / "processed"
    / "chapter6-finite-band-source"
    / "chapter6_finite_band_cross_taylor_v2.jsonl.gz"
)
CHAPTER6_FINITE_BAND_TAYLOR_CENTER_RADIUS = (
    transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS / 16.0 / 2.0**20
)
CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_CANONICAL_SHA256 = ""
CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_GZIP_SHA256 = ""


@dataclass(frozen=True)
class Chapter6WLCFiniteBandCrossTaylorRow:
    certificate_id: str
    source_fingerprint: str
    canonical_stream_sha256: str
    compressed_artifact_sha256: str
    group_record_count: int
    response: Chapter6WLCFiniteBandCrossTaylor
    exact_source_groups: bool
    artifact_verified: bool
    authoritative_source_evaluated: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("smoke", "build", "full"),
        default="smoke",
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_FINITE_BAND_TAYLOR_CHECKPOINT,
    )
    parser.add_argument(
        "--artifact",
        default=CHAPTER6_FINITE_BAND_TAYLOR_ARTIFACT,
    )
    return parser.parse_args(argv)


def _outward_l2(values: Iterable[float]) -> float:
    components = tuple(values)
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        norm = sum(
            (
                Decimal.from_float(value) ** 2
                for value in components
            ),
            Decimal(0),
        ).sqrt()
    result = float(norm)
    if Decimal.from_float(result) < norm:
        result = math.nextafter(result, math.inf)
    return result


def _center_cell(context: Any) -> Any:
    radius = CHAPTER6_FINITE_BAND_TAYLOR_CENTER_RADIUS
    return transport_checker._evaluate_l200_box(
        coordinate_bounds=((-radius, radius),) * 4,
        lambda_domain_radius=(
            transport_checker.CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS
        ),
        high_root=context.high_root,
        low_context=context.low_context,
        high_data=context.high_data,
    )


def _group_direction(context: Any, degrees: tuple[int, ...]) -> tuple[Any, bool]:
    if len(degrees) == 1:
        degree = degrees[0]
        _, arb_mat, _ = _load_flint()
        gaunt = context.gaunt_by_degree[degree]
        weight = context.weight_by_degree[degree]
        direction = _arb_matrix_from_binary64(gaunt, arb_mat) * (
            -chapter6_enclose_binary64(weight).sqrt()
        )
        return direction, True
    hull = evaluate_chapter6_arb_finite_band_energy_direction_hull(
        gaunt_matrices=tuple(
            context.gaunt_by_degree[degree] for degree in degrees
        ),
        interaction_weights=tuple(
            context.weight_by_degree[degree] for degree in degrees
        ),
        degrees=degrees,
        precision_bits=source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS,
    )
    return hull.energy_direction_ball, hull.closed


def _group_record(
    context: Any,
    center_cell: Any,
    degrees: tuple[int, ...],
) -> dict[str, Any]:
    started = time.perf_counter()
    _, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS
        direction, direction_closed = _group_direction(context, degrees)
        center_responses = tuple(
            evaluate_chapter6_arb_correlated_one_high_first_response(
                generator_coefficient_blocks=(
                    center_cell.correlated_common_generator_block_families[
                        index
                    ][:2]
                ),
                high_direction_ball=direction,
                activity_ball=center_cell.activity_ball,
                molecular_density_ball=(
                    center_cell.target_molecular_density_ball
                ),
                spectral_gap_lower=center_cell.spectral_gap_lower,
                precision_bits=(
                    source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS
                ),
            )
            for index in source_checker.CHAPTER6_FINITE_BAND_LOW_DIRECTION_INDICES
        )
        center_components = tuple(
            _outward_float_upper(
                abs(result.normalized_one_high_first_derivative_ball)
            )
            for result in center_responses
        )
        frame = chapter6_p2468_anchored_quadratic_frame()
        third_responses = tuple(
            evaluate_chapter6_arb_correlated_one_high_second_response(
                generator_coefficient_blocks=blocks[:3],
                high_direction_ball=direction,
                activity_ball=center_cell.activity_ball,
                molecular_density_ball=(
                    center_cell.target_molecular_density_ball
                ),
                spectral_gap_lower=center_cell.spectral_gap_lower,
                precision_bits=(
                    source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS
                ),
            )
            for blocks in (
                center_cell.correlated_common_generator_block_families
            )
        )
        third_tensor = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
            tuple(
                result.normalized_one_high_second_derivative_ball
                for result in third_responses
            ),
            frame=frame,
        )
    finally:
        ctx.prec = previous
    center_upper = _outward_l2(center_components)
    third_upper = float(third_tensor.frobenius_norm_upper_bound)
    center_closed = bool(
        len(center_responses) == 4
        and all(result.closed for result in center_responses)
        and math.isfinite(center_upper)
    )
    third_closed = bool(
        len(third_responses) == frame.component_count
        and all(result.closed for result in third_responses)
        and third_tensor.closed
        and math.isfinite(third_upper)
    )
    enclosed = bool(direction_closed and center_closed and third_closed)
    enclosed = bool(
        enclosed
        and context.cell.closed
        and center_cell.closed
    )
    return {
        "certificate_id": CHAPTER6_FINITE_BAND_TAYLOR_ID,
        "source_fingerprint": context.source_fingerprint,
        "degrees": list(degrees),
        "center_cross_component_uppers": list(center_components),
        "center_cross_upper": center_upper,
        "third_tensor_upper": third_upper,
        "third_tensor_scope": "certified_center_box",
        "center_box_coordinate_radius": (
            CHAPTER6_FINITE_BAND_TAYLOR_CENTER_RADIUS
        ),
        "center_cross_enclosed": center_closed,
        "third_tensor_enclosed": third_closed,
        "group_response_enclosed": enclosed,
        "elapsed_seconds": time.perf_counter() - started,
        "status": (
            "chapter6_finite_band_taylor_group_enclosed"
            if enclosed
            else "chapter6_finite_band_taylor_group_open"
        ),
    }


def _record_matches(
    record: dict[str, Any],
    *,
    source_fingerprint: str,
) -> bool:
    try:
        degrees = tuple(record["degrees"])
        components = tuple(record["center_cross_component_uppers"])
        center_upper = float(record["center_cross_upper"])
        return bool(
            record["certificate_id"] == CHAPTER6_FINITE_BAND_TAYLOR_ID
            and record["source_fingerprint"] == source_fingerprint
            and all(
                isinstance(degree, int) and not isinstance(degree, bool)
                for degree in degrees
            )
            and degrees in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
            and len(components) == 4
            and all(
                math.isfinite(float(value)) and float(value) >= 0.0
                for value in components
            )
            and math.isfinite(center_upper)
            and center_upper >= 0.0
            and center_upper
            == _outward_l2(float(value) for value in components)
            and math.isfinite(float(record["third_tensor_upper"]))
            and float(record["third_tensor_upper"]) >= 0.0
            and record["third_tensor_scope"] == "certified_center_box"
            and float(record["center_box_coordinate_radius"])
            == CHAPTER6_FINITE_BAND_TAYLOR_CENTER_RADIUS
            and record["center_cross_enclosed"] is True
            and record["third_tensor_enclosed"] is True
            and record["group_response_enclosed"] is True
            and record["status"]
            == "chapter6_finite_band_taylor_group_enclosed"
        )
    except (KeyError, TypeError, ValueError):
        return False


def _records_by_group(
    records: Iterable[dict[str, Any]],
    *,
    source_fingerprint: str,
    require_complete: bool,
) -> dict[tuple[int, ...], dict[str, Any]]:
    accepted: dict[tuple[int, ...], dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not _record_matches(
            record,
            source_fingerprint=source_fingerprint,
        ):
            raise ValueError("invalid or foreign group record")
        key = tuple(record["degrees"])
        if key in accepted:
            raise ValueError("duplicate group record")
        accepted[key] = record
    expected = set(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
    if not set(accepted).issubset(expected):
        raise ValueError("foreign group record")
    if require_complete and set(accepted) != expected:
        raise ValueError("missing group record")
    return accepted


def _canonical_stream(records: Iterable[dict[str, Any]]) -> bytes:
    ordered = sorted(records, key=lambda record: tuple(record["degrees"]))
    return b"".join(
        (
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for record in ordered
    )


def _freeze_artifact(
    path: Path,
    records: Iterable[dict[str, Any]],
) -> tuple[str, str]:
    canonical = _canonical_stream(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw,
            mtime=0,
        ) as stream:
            stream.write(canonical)
        raw.flush()
        os.fsync(raw.fileno())
    temporary.replace(path)
    compressed = path.read_bytes()
    return (
        source_checker._sha256(canonical),
        source_checker._sha256(compressed),
    )


def _artifact_hashes_match(canonical: bytes, compressed: bytes) -> bool:
    return bool(
        _valid_hash(
            CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_CANONICAL_SHA256
        )
        and _valid_hash(CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_GZIP_SHA256)
        and source_checker._sha256(canonical)
        == CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_CANONICAL_SHA256
        and source_checker._sha256(compressed)
        == CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_GZIP_SHA256
    )


def _build_row(
    *,
    records: Iterable[dict[str, Any]],
    source_fingerprint: str,
    canonical_stream_sha256: str,
    compressed_artifact_sha256: str,
    fourth_tensor_upper: float,
    low_box_euclidean_radius: float,
    fourth_tensor_certified: bool,
    authoritative_source_evaluated: bool,
    artifact_verified: bool,
) -> Chapter6WLCFiniteBandCrossTaylorRow:
    accepted = _records_by_group(
        records,
        source_fingerprint=source_fingerprint,
        require_complete=True,
    )
    ordered = tuple(
        accepted[group] for group in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
    )
    prerequisite = bool(
        authoritative_source_evaluated and artifact_verified
    )
    response = evaluate_chapter6_wlc_finite_band_cross_taylor(
        support_groups=CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
        center_cross_upper=_outward_l2(
            float(record["center_cross_upper"]) for record in ordered
        ),
        third_tensor_upper=_outward_l2(
            float(record["third_tensor_upper"]) for record in ordered
        ),
        fourth_tensor_upper=fourth_tensor_upper,
        low_box_euclidean_radius=low_box_euclidean_radius,
        center_cross_certified=prerequisite,
        third_tensor_certified=prerequisite,
        fourth_tensor_certified=bool(
            fourth_tensor_certified and prerequisite
        ),
        authoritative_source_evaluated=prerequisite,
    )
    return Chapter6WLCFiniteBandCrossTaylorRow(
        certificate_id=CHAPTER6_FINITE_BAND_TAYLOR_ID,
        source_fingerprint=source_fingerprint,
        canonical_stream_sha256=canonical_stream_sha256,
        compressed_artifact_sha256=compressed_artifact_sha256,
        group_record_count=len(accepted),
        response=response,
        exact_source_groups=True,
        artifact_verified=bool(artifact_verified),
        authoritative_source_evaluated=bool(
            authoritative_source_evaluated
        ),
        status=(
            "chapter6_finite_band_cross_taylor_artifact_closed"
            if response.closed
            else "chapter6_finite_band_cross_taylor_artifact_open"
        ),
    )


def _synthetic_records() -> tuple[dict[str, Any], ...]:
    group_count = len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
    component = 0.0179 / math.sqrt(group_count) / 2.0
    center = _outward_l2((component,) * 4)
    third = 0.14 / math.sqrt(group_count)
    return tuple(
        {
            "certificate_id": CHAPTER6_FINITE_BAND_TAYLOR_ID,
            "source_fingerprint": "0" * 64,
            "degrees": list(group),
            "center_cross_component_uppers": [component] * 4,
            "center_cross_upper": center,
            "third_tensor_upper": third,
            "third_tensor_scope": "certified_center_box",
            "center_box_coordinate_radius": (
                CHAPTER6_FINITE_BAND_TAYLOR_CENTER_RADIUS
            ),
            "center_cross_enclosed": True,
            "third_tensor_enclosed": True,
            "group_response_enclosed": True,
            "status": "chapter6_finite_band_taylor_group_enclosed",
        }
        for group in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
    )


def _evaluate_smoke_row() -> Chapter6WLCFiniteBandCrossTaylorRow:
    return _build_row(
        records=_synthetic_records(),
        source_fingerprint="0" * 64,
        canonical_stream_sha256="0" * 64,
        compressed_artifact_sha256="0" * 64,
        fourth_tensor_upper=2098.77,
        low_box_euclidean_radius=0.0005625,
        fourth_tensor_certified=False,
        authoritative_source_evaluated=False,
        artifact_verified=False,
    )


def _c1_row(
    *,
    expected_source_state_fingerprint: str,
    required_energy_radius: float,
) -> Any:
    row = c1_checker._evaluate_full_row()
    if c1_checker._failed_gate(row) is not None:
        raise RuntimeError("P10/P12 C1 provenance audit did not close")
    if not row.single_source_operator_certified:
        raise RuntimeError("P10/P12 C1 is not a single-source certificate")
    if row.source_state_fingerprint != expected_source_state_fingerprint:
        raise RuntimeError("P10/P12 C1 source-state mismatch")
    if not (
        row.coordinate_normalization == "interaction-energy-whitened-v1"
        and 0.0 < required_energy_radius <= row.source_energy_radius
    ):
        raise RuntimeError("P10/P12 C1 coordinate or radius mismatch")
    return row


def _evaluate_full_row(
    artifact_path: str = CHAPTER6_FINITE_BAND_TAYLOR_ARTIFACT,
    *,
    context: Any | None = None,
) -> Chapter6WLCFiniteBandCrossTaylorRow:
    if context is None:
        context = source_checker._authoritative_context()
    c1 = _c1_row(
        expected_source_state_fingerprint=context.source_state_fingerprint,
        required_energy_radius=2.0 * context.low_coordinate_radius,
    )
    path = Path(artifact_path)
    compressed = path.read_bytes()
    canonical = gzip.decompress(compressed)
    records = tuple(
        json.loads(line)
        for line in canonical.decode("utf-8").splitlines()
        if line.strip()
    )
    verified = bool(
        canonical == _canonical_stream(records)
        and _artifact_hashes_match(canonical, compressed)
    )
    return _build_row(
        records=records,
        source_fingerprint=context.source_fingerprint,
        canonical_stream_sha256=source_checker._sha256(canonical),
        compressed_artifact_sha256=source_checker._sha256(compressed),
        fourth_tensor_upper=c1.maximum_complete_c1_upper,
        low_box_euclidean_radius=2.0 * context.low_coordinate_radius,
        fourth_tensor_certified=True,
        authoritative_source_evaluated=True,
        artifact_verified=verified,
    )


def _build_artifact(
    checkpoint_path: str,
    artifact_path: str,
) -> Chapter6WLCFiniteBandCrossTaylorRow:
    context = source_checker._authoritative_context()
    center = _center_cell(context)
    checkpoint = Path(checkpoint_path)
    accepted = _records_by_group(
        source_checker._read_jsonl(checkpoint),
        source_fingerprint=context.source_fingerprint,
        require_complete=False,
    )
    for group in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS:
        if group in accepted:
            continue
        record = _group_record(context, center, group)
        if not _record_matches(
            record,
            source_fingerprint=context.source_fingerprint,
        ):
            raise RuntimeError(f"{group} Taylor response did not close")
        source_checker._append_checkpoint(checkpoint, record)
        accepted[group] = record
        print(
            f"checkpoint={len(accepted)}/"
            f"{len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)} "
            f"degrees={group} "
            f"elapsed={float(record['elapsed_seconds']):.3f}s",
            flush=True,
        )
    canonical_hash, compressed_hash = _freeze_artifact(
        Path(artifact_path),
        accepted.values(),
    )
    compressed = Path(artifact_path).read_bytes()
    canonical = gzip.decompress(compressed)
    c1 = _c1_row(
        expected_source_state_fingerprint=context.source_state_fingerprint,
        required_energy_radius=2.0 * context.low_coordinate_radius,
    )
    return _build_row(
        records=accepted.values(),
        source_fingerprint=context.source_fingerprint,
        canonical_stream_sha256=canonical_hash,
        compressed_artifact_sha256=compressed_hash,
        fourth_tensor_upper=c1.maximum_complete_c1_upper,
        low_box_euclidean_radius=2.0 * context.low_coordinate_radius,
        fourth_tensor_certified=True,
        authoritative_source_evaluated=True,
        artifact_verified=_artifact_hashes_match(canonical, compressed),
    )


def _valid_hash(value: str) -> bool:
    return bool(
        len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _failed_gate(
    row: Chapter6WLCFiniteBandCrossTaylorRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCFiniteBandCrossTaylorRow):
        return "row_type"
    if not (
        row.certificate_id == CHAPTER6_FINITE_BAND_TAYLOR_ID
        and _valid_hash(row.source_fingerprint)
        and _valid_hash(row.canonical_stream_sha256)
        and _valid_hash(row.compressed_artifact_sha256)
        and row.group_record_count
        == len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
        and row.exact_source_groups
    ):
        return "artifact"
    if not (
        not row.response.nonzero_high_correction_base
        and not row.response.continuum_source
        and not row.response.continuum_coercivity
        and not row.response.full_sphere
    ):
        return "claim_boundary"
    if expected_full:
        if not (
            row.artifact_verified
            and row.authoritative_source_evaluated
            and row.response.closed
            and row.status
            == "chapter6_finite_band_cross_taylor_artifact_closed"
        ):
            return "taylor_cross"
    elif not (
        not row.artifact_verified
        and not row.authoritative_source_evaluated
        and not row.response.closed
        and row.status
        == "chapter6_finite_band_cross_taylor_artifact_open"
    ):
        return "smoke_boundary"
    return None


def _print_row(row: Chapter6WLCFiniteBandCrossTaylorRow) -> None:
    response = row.response
    print(f"source_fingerprint={row.source_fingerprint}")
    print(f"group_record_count={row.group_record_count}")
    print(f"center_cross_upper={response.center_cross_upper:.15g}")
    print(f"third_tensor_upper={response.third_tensor_upper:.15g}")
    print(f"fourth_tensor_upper={response.fourth_tensor_upper:.15g}")
    print(
        "quadratic_remainder_upper="
        f"{response.quadratic_remainder_upper:.15g}"
    )
    print(f"taylor_cross_upper={response.taylor_cross_upper:.15g}")
    print(
        "nonzero_high_correction_base="
        f"{int(response.nonzero_high_correction_base)}"
    )
    print(f"continuum_source={int(response.continuum_source)}")
    print(f"continuum_coercivity={int(response.continuum_coercivity)}")
    print(f"full_sphere={int(response.full_sphere)}")


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCFiniteBandCrossTaylorRow]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    if evaluator is not None:
        row = evaluator()
    elif arguments.mode == "smoke":
        row = _evaluate_smoke_row()
    elif arguments.mode == "build":
        row = _build_artifact(arguments.checkpoint, arguments.artifact)
    else:
        row = _evaluate_full_row(arguments.artifact)
    print(f"mode={arguments.mode}")
    _print_row(row)
    failure = _failed_gate(
        row,
        expected_full=arguments.mode in ("build", "full"),
    )
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    if arguments.mode == "smoke":
        print("check=passed: smoke structure only; no certificate evaluated")
    else:
        print(
            "check=passed: finite-band cross Taylor transport certified; "
            "continuum source remains open"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
