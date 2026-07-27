#!/usr/bin/env python3
"""Transport the Chapter 6 P12+ fixed-mass tail leaf by leaf."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import time
from typing import Any

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import check_chapter6_wlc_p12_plus_c34_cover as cover_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p12_plus_c34_cover as cover_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_high_degree_envelope import (
    evaluate_chapter6_high_degree_exterior_envelope,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_normalized_high_block_operator_envelope,
)
from chromonic.chapter6_wlc_length_moment_majorant import (
    evaluate_chapter6_arb_scalar_length_moment_majorant,
)
from chromonic.chapter6_wlc_multiplier_schur import (
    evaluate_chapter6_base_multiplier_shift_bracket,
    evaluate_chapter6_fixed_mass_multiplier_schur_majorant,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_marked_tail_aggregate_mass_jet,
)


CHAPTER6_P12_LEAFWISE_TAIL_PRECISION_BITS = 128
CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_WORKERS = 8
CHAPTER6_P12_LEAFWISE_TAIL_CERTIFICATE_ID = (
    "chapter6-p12-plus-leafwise-fixed-mass-tail-v1"
)
CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_SOURCE = (
    "data/processed/chapter6-p12-plus-c34/"
    "chapter6_p12_plus_c34_cover_v1.jsonl.gz"
)
CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p12_plus_leafwise_tail_v1.jsonl"
)


@dataclass(frozen=True)
class Chapter6WLCP12PlusLeafwiseTailRow:
    precision_bits: int
    minimum_high_degree: int
    finite_angular_maximum_degree: int
    exterior_angular_minimum_degree: int
    source_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    worker_count: int
    high_generator_square_sum_upper: float
    maximum_p122_tail_fixed_mass_c2_upper: float
    maximum_p122_tail_fixed_mass_c2_leaf_id: str
    normalized_c2_target: float
    maximum_fixed_mass_total_normalized_c3_upper: float
    maximum_fixed_mass_total_normalized_c3_leaf_id: str
    normalized_c3_target: float
    maximum_fixed_mass_total_normalized_c4_upper: float
    maximum_fixed_mass_total_normalized_c4_leaf_id: str
    normalized_c4_target: float
    fixed_mass_c2_tail_margin_factor: float
    fixed_mass_total_c3_margin_factor: float
    fixed_mass_total_c4_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p12_plus_c34_source_artifact_verified: bool
    every_leaf_tail_enclosed: bool
    infinite_chain_length_sum_certified: bool
    p12_plus_leafwise_fixed_mass_tail_enclosed: bool
    p12_plus_full_c2_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


_WORKER_CONTEXT: Any = None


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--workers",
        type=int,
        default=CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--source",
        default=CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_SOURCE,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_CHECKPOINT,
    )
    return parser.parse_args(argv)


def _load_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.exists():
        return ()
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", encoding="utf-8") as stream:
        return tuple(
            json.loads(line)
            for line in stream
            if line.strip()
        )


def _load_source_records(path: Path) -> tuple[dict[str, Any], ...]:
    records = {}
    for record in _load_jsonl(path):
        if (
            record.get("certificate_id")
            == cover_checker.CHAPTER6_P12_PLUS_C34_CERTIFICATE_ID
        ):
            records[str(record["bounds_key"])] = record
    return tuple(records[key] for key in sorted(records))


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    records = {}
    for record in _load_jsonl(path):
        if (
            record.get("certificate_id")
            == CHAPTER6_P12_LEAFWISE_TAIL_CERTIFICATE_ID
        ):
            records[str(record["bounds_key"])] = record
    return records


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    if path.suffix == ".gz":
        raise ValueError("a compressed checkpoint is replay-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _p12_square_sum_and_c2_target(root: Any, context: Any) -> tuple[float, float]:
    envelope = evaluate_chapter6_high_degree_exterior_envelope(
        normalized_exterior_frobenius_constant=1.0,
        molecular_density=float(root.result.state.target_molecular_density),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        minimum_high_degree=12,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        normalized_marker_enclosed=True,
    )
    square_sum = envelope.high_generator_square_sum_upper
    target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=square_sum,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=(
            envelope.onsager_square_tail_enclosed
        ),
    ).maximum_normalized_response_constant
    return square_sum, target


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    operator = evaluate_chapter6_normalized_high_block_operator_envelope(
        high_multiplicity=4,
        block_count=3,
    )
    density_lower = math.nextafter(
        float(context.target_molecular_density),
        0.0,
    )
    square_sum, c2_target = _p12_square_sum_and_c2_target(root, context)
    _WORKER_CONTEXT = (
        root,
        context,
        operator,
        density_lower,
        square_sum,
        c2_target,
    )


def _evaluate_worker_record(record: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        (
            root,
            context,
            operator,
            density_lower,
            square_sum,
            c2_target,
        ) = _WORKER_CONTEXT
        (
            _,
            base_comparison,
            _,
            _,
            _,
            _,
            source_cross_closed,
            source_support_exhausted,
        ) = matched_checker._source_cross_data(
            root,
            projected_spectral_gap_lower=float(
                record["spectral_gap_lower"]
            ),
            generator_displacement_upper=float(
                record["generator_displacement_upper"]
            ),
            lambda_displacement_upper=float(
                record["lambda_displacement_upper"]
            ),
        )
        multipliers = tuple(
            float(value)
            for value in record["c4_multiplier_coefficient_uppers"]
        )
        tail = evaluate_chapter6_arb_marked_tail_aggregate_mass_jet(
            base_comparison_matrix=base_comparison,
            direction_block_norm_matrix=operator.block_operator_norm_upper,
            multiplier_coefficient_absolute_uppers=multipliers,
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            precision_bits=CHAPTER6_P12_LEAFWISE_TAIL_PRECISION_BITS,
        )
        tail_c2 = math.nextafter(
            math.factorial(2)
            * tail.aggregate_coefficient_upper_bounds[2]
            / density_lower,
            math.inf,
        )
        tail_c3 = math.nextafter(
            math.factorial(3)
            * tail.aggregate_coefficient_upper_bounds[3]
            / density_lower,
            math.inf,
        )
        tail_c4 = math.nextafter(
            math.factorial(4)
            * tail.aggregate_coefficient_upper_bounds[4]
            / density_lower,
            math.inf,
        )
        generator_norms = (
            math.nextafter(
                operator.signed_sum_operator_norm_upper + multipliers[0],
                math.inf,
            ),
            *multipliers[1:],
        )
        scalar_gap = min(
            float(record["fixed_mass_spectral_gap_lower"]),
            tail.marked_majorant_gap_lower,
        )
        moments = evaluate_chapter6_arb_scalar_length_moment_majorant(
            spectral_gap_lower=scalar_gap,
            activity_prefactor=context.activity_prefactor,
            generator_coefficient_norm_uppers=generator_norms,
            maximum_length_moment=5,
            precision_bits=CHAPTER6_P12_LEAFWISE_TAIL_PRECISION_BITS,
        )
        base_shift = evaluate_chapter6_base_multiplier_shift_bracket(
            base_mass_residual_upper=tail.mass_coefficient_upper_bounds[0],
            mass_susceptibility_lower=float(
                record["mass_susceptibility_lower"]
            ),
            third_length_moment_upper=(
                moments.length_moment_coefficient_upper_bounds[3][0]
            ),
        )
        schur = evaluate_chapter6_fixed_mass_multiplier_schur_majorant(
            mass_residual_coefficient_uppers=(
                0.0,
                *tail.mass_coefficient_upper_bounds[1:],
            ),
            length_moment_coefficient_absolute_uppers=tuple(
                moments.length_moment_coefficient_upper_bounds[order]
                for order in range(2, 6)
            ),
            mass_susceptibility_lower=(
                base_shift.endpoint_susceptibility_lower
            ),
            molecular_density=density_lower,
        )
        schur_c2 = math.nextafter(
            math.factorial(2)
            * schur.legendre_correction_coefficient_uppers[2]
            / density_lower,
            math.inf,
        )
        schur_c3 = math.nextafter(
            math.factorial(3)
            * schur.legendre_correction_coefficient_uppers[3]
            / density_lower,
            math.inf,
        )
        fixed_mass_c2_tail = math.nextafter(
            tail_c2 + schur_c2,
            math.inf,
        )
        fixed_mass_c3_total = math.nextafter(
            float(record["normalized_c3_upper"])
            + tail_c3
            + schur_c3,
            math.inf,
        )
        fixed_mass_c4_total = math.nextafter(
            float(record["normalized_c4_upper"])
            + tail_c4
            + schur.normalized_c4_correction_upper,
            math.inf,
        )
        c3_target = float(record["normalized_c3_target"])
        c4_target = float(record["normalized_c4_target"])
        closed = bool(
            cover_checker._outcome_passes(record)
            and source_cross_closed
            and source_support_exhausted
            and operator.closed
            and tail.closed
            and moments.closed
            and base_shift.closed
            and schur.closed
            and fixed_mass_c2_tail < c2_target
            and fixed_mass_c3_total < c3_target
            and fixed_mass_c4_total < c4_target
        )
        return {
            "certificate_id": CHAPTER6_P12_LEAFWISE_TAIL_CERTIFICATE_ID,
            "source_certificate_id": record["certificate_id"],
            "leaf_id": record["leaf_id"],
            "bounds_key": record["bounds_key"],
            "ok": True,
            "error": "",
            "high_generator_square_sum_upper": square_sum,
            "p122_tail_normalized_c2_upper": tail_c2,
            "p122_tail_normalized_c3_upper": tail_c3,
            "p122_tail_normalized_c4_upper": tail_c4,
            "schur_normalized_c2_correction_upper": schur_c2,
            "schur_normalized_c3_correction_upper": schur_c3,
            "schur_normalized_c4_correction_upper": (
                schur.normalized_c4_correction_upper
            ),
            "p122_tail_fixed_mass_c2_upper": fixed_mass_c2_tail,
            "fixed_mass_total_normalized_c3_upper": fixed_mass_c3_total,
            "fixed_mass_total_normalized_c4_upper": fixed_mass_c4_total,
            "normalized_c2_target": c2_target,
            "normalized_c3_target": c3_target,
            "normalized_c4_target": c4_target,
            "source_cross_support_exhausted": (
                source_cross_closed and source_support_exhausted
            ),
            "infinite_chain_length_sum_certified": (
                tail.infinite_length_sum_certified
                and moments.exact_infinite_length_sum_certified
            ),
            "leafwise_fixed_mass_tail_enclosed": closed,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_P12_LEAFWISE_TAIL_CERTIFICATE_ID,
            "source_certificate_id": record.get("certificate_id", ""),
            "leaf_id": record.get("leaf_id", ""),
            "bounds_key": record.get("bounds_key", ""),
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _outcome_passes(outcome: dict[str, Any]) -> bool:
    return bool(
        outcome.get("ok", False)
        and outcome.get("source_cross_support_exhausted", False)
        and outcome.get("infinite_chain_length_sum_certified", False)
        and outcome.get("leafwise_fixed_mass_tail_enclosed", False)
        and math.isfinite(
            float(
                outcome.get(
                    "fixed_mass_total_normalized_c4_upper",
                    math.inf,
                )
            )
        )
        and float(outcome["p122_tail_fixed_mass_c2_upper"])
        < float(outcome["normalized_c2_target"])
        and float(outcome["fixed_mass_total_normalized_c3_upper"])
        < float(outcome["normalized_c3_target"])
        and float(outcome["fixed_mass_total_normalized_c4_upper"])
        < float(outcome["normalized_c4_target"])
    )


def _evaluate_full_row(
    *,
    worker_count: int,
    source_path: str,
    checkpoint_path: str,
) -> Chapter6WLCP12PlusLeafwiseTailRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    started = time.perf_counter()
    source = _load_source_records(Path(source_path))
    source_valid = bool(
        len(source) == 478
        and all(cover_checker._outcome_passes(record) for record in source)
    )
    if not source_valid:
        raise RuntimeError("the P12+ C34 source artifact is not closed")
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(checkpoint)
    pending = [
        record
        for record in source
        if str(record["bounds_key"]) not in outcomes
    ]
    completed_new = 0
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_context,
    ) as executor:
        futures = {
            executor.submit(_evaluate_worker_record, record): record
            for record in pending
        }
        for future in as_completed(futures):
            outcome = future.result()
            outcomes[str(outcome["bounds_key"])] = outcome
            _append_checkpoint(checkpoint, outcome)
            completed_new += 1
            print(
                "leaf_progress="
                f"{completed_new} "
                f"leaf={outcome['leaf_id']} "
                f"ok={int(bool(outcome['ok']))} "
                f"budget={int(_outcome_passes(outcome))} "
                f"remaining={len(futures) - completed_new} "
                f"elapsed={float(outcome['elapsed_seconds']):.2f}",
                flush=True,
            )
    retained = []
    failures = []
    for record in source:
        outcome = outcomes.get(str(record["bounds_key"]))
        if outcome is None:
            failures.append(f"{record['leaf_id']}:missing")
        elif _outcome_passes(outcome):
            retained.append(outcome)
        else:
            failures.append(
                f"{record['leaf_id']}:"
                f"{outcome.get('error') or 'tail_budget'}"
            )

    def maximum(field: str) -> tuple[float, str]:
        if not retained:
            return math.inf, ""
        outcome = max(retained, key=lambda item: float(item[field]))
        return float(outcome[field]), str(outcome["leaf_id"])

    maximum_c2, maximum_c2_leaf = maximum(
        "p122_tail_fixed_mass_c2_upper"
    )
    maximum_c3, maximum_c3_leaf = maximum(
        "fixed_mass_total_normalized_c3_upper"
    )
    maximum_c4, maximum_c4_leaf = maximum(
        "fixed_mass_total_normalized_c4_upper"
    )
    square_sum = (
        float(retained[0]["high_generator_square_sum_upper"])
        if retained
        else math.inf
    )
    c2_target = (
        min(float(item["normalized_c2_target"]) for item in retained)
        if retained
        else -math.inf
    )
    c3_target = (
        min(float(item["normalized_c3_target"]) for item in retained)
        if retained
        else -math.inf
    )
    c4_target = (
        min(float(item["normalized_c4_target"]) for item in retained)
        if retained
        else -math.inf
    )
    enclosed = bool(
        source_valid
        and not failures
        and len(retained) == len(source) == 478
        and maximum_c2 < c2_target
        and maximum_c3 < c3_target
        and maximum_c4 < c4_target
    )
    return Chapter6WLCP12PlusLeafwiseTailRow(
        precision_bits=CHAPTER6_P12_LEAFWISE_TAIL_PRECISION_BITS,
        minimum_high_degree=12,
        finite_angular_maximum_degree=120,
        exterior_angular_minimum_degree=122,
        source_leaf_count=len(source),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        worker_count=worker_count,
        high_generator_square_sum_upper=square_sum,
        maximum_p122_tail_fixed_mass_c2_upper=maximum_c2,
        maximum_p122_tail_fixed_mass_c2_leaf_id=maximum_c2_leaf,
        normalized_c2_target=c2_target,
        maximum_fixed_mass_total_normalized_c3_upper=maximum_c3,
        maximum_fixed_mass_total_normalized_c3_leaf_id=maximum_c3_leaf,
        normalized_c3_target=c3_target,
        maximum_fixed_mass_total_normalized_c4_upper=maximum_c4,
        maximum_fixed_mass_total_normalized_c4_leaf_id=maximum_c4_leaf,
        normalized_c4_target=c4_target,
        fixed_mass_c2_tail_margin_factor=c2_target / maximum_c2,
        fixed_mass_total_c3_margin_factor=c3_target / maximum_c3,
        fixed_mass_total_c4_margin_factor=c4_target / maximum_c4,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        p12_plus_c34_source_artifact_verified=source_valid,
        every_leaf_tail_enclosed=enclosed,
        infinite_chain_length_sum_certified=enclosed,
        p12_plus_leafwise_fixed_mass_tail_enclosed=enclosed,
        p12_plus_full_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_p12_plus_leafwise_fixed_mass_tail_closed"
            if enclosed
            else "chapter6_p12_plus_leafwise_fixed_mass_tail_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCP12PlusLeafwiseTailRow:
    return Chapter6WLCP12PlusLeafwiseTailRow(
        precision_bits=CHAPTER6_P12_LEAFWISE_TAIL_PRECISION_BITS,
        minimum_high_degree=12,
        finite_angular_maximum_degree=120,
        exterior_angular_minimum_degree=122,
        source_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        worker_count=CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_WORKERS,
        high_generator_square_sum_upper=0.335,
        maximum_p122_tail_fixed_mass_c2_upper=0.5,
        maximum_p122_tail_fixed_mass_c2_leaf_id="4.0.0.0",
        normalized_c2_target=3290.0,
        maximum_fixed_mass_total_normalized_c3_upper=1400.0,
        maximum_fixed_mass_total_normalized_c3_leaf_id="4.0.0.0",
        normalized_c3_target=6959.0,
        maximum_fixed_mass_total_normalized_c4_upper=22300.0,
        maximum_fixed_mass_total_normalized_c4_leaf_id="4.0.0.0",
        normalized_c4_target=24039.0,
        fixed_mass_c2_tail_margin_factor=3290.0 / 0.5,
        fixed_mass_total_c3_margin_factor=6959.0 / 1400.0,
        fixed_mass_total_c4_margin_factor=24039.0 / 22300.0,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p12_plus_c34_source_artifact_verified=True,
        every_leaf_tail_enclosed=True,
        infinite_chain_length_sum_certified=True,
        p12_plus_leafwise_fixed_mass_tail_enclosed=True,
        p12_plus_full_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_p12_plus_leafwise_fixed_mass_tail_closed",
    )


def _failed_gate(
    row: Chapter6WLCP12PlusLeafwiseTailRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_P12_LEAFWISE_TAIL_PRECISION_BITS
        and row.minimum_high_degree == 12
        and row.finite_angular_maximum_degree == 120
        and row.exterior_angular_minimum_degree == 122
        and row.source_leaf_count == row.enclosed_leaf_count == 478
        and row.failed_leaf_count == 0
    ):
        return "configuration"
    diagnostics = (
        row.high_generator_square_sum_upper,
        row.maximum_p122_tail_fixed_mass_c2_upper,
        row.normalized_c2_target,
        row.maximum_fixed_mass_total_normalized_c3_upper,
        row.normalized_c3_target,
        row.maximum_fixed_mass_total_normalized_c4_upper,
        row.normalized_c4_target,
        row.fixed_mass_c2_tail_margin_factor,
        row.fixed_mass_total_c3_margin_factor,
        row.fixed_mass_total_c4_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.high_generator_square_sum_upper > 0.0
        and row.maximum_p122_tail_fixed_mass_c2_upper
        < row.normalized_c2_target
        and row.maximum_fixed_mass_total_normalized_c3_upper
        < row.normalized_c3_target
        and row.maximum_fixed_mass_total_normalized_c4_upper
        < row.normalized_c4_target
        and row.fixed_mass_c2_tail_margin_factor > 1.0
        and row.fixed_mass_total_c3_margin_factor > 1.0
        and row.fixed_mass_total_c4_margin_factor > 1.0
        and row.p12_plus_c34_source_artifact_verified
        and row.every_leaf_tail_enclosed
        and row.infinite_chain_length_sum_certified
        and row.p12_plus_leafwise_fixed_mass_tail_enclosed
        and row.status
        == "chapter6_p12_plus_leafwise_fixed_mass_tail_closed"
    ):
        return "tail_budget"
    if not (
        not row.p12_plus_full_c2_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP12PlusLeafwiseTailRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            source_path=arguments.source,
            checkpoint_path=arguments.checkpoint,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"enclosed_leaf_count={row.enclosed_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(
        "maximum_p122_tail_fixed_mass_c2_upper="
        f"{row.maximum_p122_tail_fixed_mass_c2_upper:.15g}"
    )
    print(
        "maximum_fixed_mass_total_normalized_c3_upper="
        f"{row.maximum_fixed_mass_total_normalized_c3_upper:.15g}"
    )
    print(
        "maximum_fixed_mass_total_normalized_c4_upper="
        f"{row.maximum_fixed_mass_total_normalized_c4_upper:.15g}"
    )
    print(
        "maximum_fixed_mass_total_normalized_c4_leaf_id="
        f"{row.maximum_fixed_mass_total_normalized_c4_leaf_id}"
    )
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(
        "fixed_mass_total_c4_margin_factor="
        f"{row.fixed_mass_total_c4_margin_factor:.15g}"
    )
    print(
        "p12_plus_leafwise_fixed_mass_tail_enclosed="
        f"{int(row.p12_plus_leafwise_fixed_mass_tail_enclosed)}"
    )
    print(f"p12_plus_full_c2_enclosed={int(row.p12_plus_full_c2_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P12+ leafwise fixed-mass tail enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
