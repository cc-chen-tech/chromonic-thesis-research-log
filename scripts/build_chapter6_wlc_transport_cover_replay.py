#!/usr/bin/env python3
"""Build the immutable Chapter 6 transport replay from the audited v3 cover."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from pathlib import Path

try:
    from scripts import (
        check_chapter6_wlc_arb_p2468_box as box_checker,
        check_chapter6_wlc_l60_l200_low_tensor_transport as transport_checker,
        check_chapter6_wlc_source_contraction as source_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_l60_l200_low_tensor_transport as transport_checker
    import check_chapter6_wlc_source_contraction as source_checker


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=transport_checker.CHAPTER6_TRANSPORT_COVER_ARTIFACT,
    )
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    output = arguments.output.resolve()
    source = transport_checker.CHAPTER6_TRANSPORT_COVER_SOURCE_ARTIFACT.resolve()
    if output == source or output.suffix != ".gz":
        raise ValueError("output must be a distinct gzip replay artifact")

    low_root = source_checker._authoritative_l60_root()
    low_context = box_checker._authoritative_context_from_root(low_root)
    (
        source_tasks,
        _,
        hull,
        c3_target,
        c4_target,
        run_fingerprint,
    ) = transport_checker._transport_cover_contract(low_root, low_context)
    payload = transport_checker._build_transport_cover_replay_payload(
        source_path=source,
        expected_source_compressed_sha256=(
            transport_checker.CHAPTER6_TRANSPORT_COVER_SOURCE_COMPRESSED_SHA256
        ),
        expected_source_uncompressed_sha256=(
            transport_checker.CHAPTER6_TRANSPORT_COVER_SOURCE_UNCOMPRESSED_SHA256
        ),
        run_fingerprint=run_fingerprint,
        source_tasks=source_tasks,
        high_degrees=hull.high_degrees,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        c3_target=c3_target,
        c4_target=c4_target,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    uncompressed = gzip.decompress(payload)
    print(f"artifact={output}")
    print(f"records={len(source_tasks)}")
    print(f"run_fingerprint={run_fingerprint}")
    print(f"compressed_sha256={hashlib.sha256(payload).hexdigest()}")
    print(
        "uncompressed_sha256="
        f"{hashlib.sha256(uncompressed).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
