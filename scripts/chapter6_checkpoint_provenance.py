"""Exact provenance helpers for Chapter 6 scientific checkpoints."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _arb_exact_binary_tuple(value: Any) -> tuple[int, int, int, int]:
    midpoint_mantissa, midpoint_exponent = value.mid().man_exp()
    radius_mantissa, radius_exponent = value.rad().man_exp()
    return (
        int(midpoint_mantissa),
        int(midpoint_exponent),
        int(radius_mantissa),
        int(radius_exponent),
    )


def arb_matrix_exact_sha256(matrix: Any) -> str:
    rows = int(matrix.nrows())
    columns = int(matrix.ncols())
    payload = {
        "rows": rows,
        "columns": columns,
        "entries": tuple(
            _arb_exact_binary_tuple(matrix[row, column])
            for row in range(rows)
            for column in range(columns)
        ),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
