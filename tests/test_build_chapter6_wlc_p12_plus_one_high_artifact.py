from __future__ import annotations

import math

import pytest

from scripts import build_chapter6_wlc_p12_plus_one_high_artifact as builder
from scripts import check_chapter6_wlc_p12_plus_one_high_cover as cover


def _task(
    leaf_id: str,
    offset: float,
) -> tuple[str, int, tuple[tuple[float, float], ...]]:
    return (
        leaf_id,
        0,
        tuple(
            (offset + axis, offset + axis + 0.5)
            for axis in range(4)
        ),
    )


def _v2_record(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
    *,
    strategy: str,
) -> dict[str, object]:
    leaf_id, depth, bounds = task
    finite = 100.0
    tail = 50.0
    complete = 111.80339887498951
    target = 2701.73608171408
    group_sizes = (10, 10) if strategy == "legacy-2" else (3, 6, 1, 1, 6, 3)
    return {
        "certificate_id": cover.CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "leaf_id": leaf_id,
        "depth": depth,
        "bounds": bounds,
        "bounds_key": cover._bounds_key(bounds),
        "precision_bits": 128,
        "finite_hull_strategy": strategy,
        "finite_hull_group_count": len(group_sizes),
        "finite_hull_group_sizes": group_sizes,
        "ok": True,
        "error": "",
        "finite_band_frobenius_upper": finite,
        "insertion_degree_tail_frobenius_upper": tail,
        "complete_frobenius_upper": complete,
        "mixed_fourth_target": target,
        "target_margin_factor": target / complete,
        "projected_spectral_gap_lower": 0.1,
        "p2468_leaf_enclosed": True,
        "every_finite_degree_enclosed": True,
        "insertion_degree_tail_enclosed": True,
        "p12_plus_one_high_sector_enclosed": True,
        "elapsed_seconds": 1.0,
    }


def _v1_record(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, object]:
    record = _v2_record(task, strategy="legacy-2")
    for field in (
        "precision_bits",
        "finite_hull_strategy",
        "finite_hull_group_count",
        "finite_hull_group_sizes",
    ):
        record.pop(field)
    record["certificate_id"] = builder.CHAPTER6_P12_PLUS_ONE_HIGH_V1_CERTIFICATE_ID
    return record


def test_normalize_legacy_record_binds_v2_identity_and_strategy():
    task = _task("ordinary", 0.0)

    normalized = builder.normalize_legacy_record(_v1_record(task), task)

    assert normalized["certificate_id"] == (
        cover.CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID
    )
    assert normalized["finite_hull_strategy"] == "legacy-2"
    assert normalized["finite_hull_group_count"] == 2
    assert normalized["finite_hull_group_sizes"] == (10, 10)
    assert cover.record_matches_task(normalized, task)


def test_normalize_legacy_record_rejects_the_support_fallback_leaf():
    task = _task("4.3.0.1", 8.0)

    with pytest.raises(ValueError, match="support-6"):
        builder.normalize_legacy_record(_v1_record(task), task)


def test_merge_replaces_only_the_failed_fallback_with_support_record():
    ordinary = _task("ordinary", 0.0)
    fallback = _task("4.3.0.1", 8.0)
    failed_fallback = {
        **_v1_record(fallback),
        "ok": False,
        "error": "ValueError:nonfinite interval",
    }

    merged = builder.merge_records(
        (ordinary, fallback),
        legacy_records=(_v1_record(ordinary), failed_fallback),
        support_records=(_v2_record(fallback, strategy="support-6"),),
    )

    assert tuple(record["leaf_id"] for record in merged) == (
        "ordinary",
        "4.3.0.1",
    )
    assert tuple(record["finite_hull_strategy"] for record in merged) == (
        "legacy-2",
        "support-6",
    )
    assert all(record["ok"] is True for record in merged)


def test_merge_rejects_duplicate_passing_legacy_rows():
    ordinary = _task("ordinary", 0.0)
    record = _v1_record(ordinary)

    with pytest.raises(ValueError, match="duplicate"):
        builder.merge_records(
            (ordinary,),
            legacy_records=(record, record),
            support_records=(),
        )


def test_merge_rejects_tampered_complete_norm():
    ordinary = _task("ordinary", 0.0)
    tampered = {
        **_v1_record(ordinary),
        "complete_frobenius_upper": math.nextafter(1.0, math.inf),
    }

    with pytest.raises(ValueError, match="invalid"):
        builder.merge_records(
            (ordinary,),
            legacy_records=(tampered,),
            support_records=(),
        )
