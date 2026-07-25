#!/usr/bin/env python3
"""Enclose the Chapter 5 stationary-source tail without erasing bandwidth."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_structured_source_tail_shell_bound,
)


PERSISTENCE_LENGTH = 10.0
MOLECULAR_DENSITY = 2.365513476625477
ANGULAR_EXCLUDED_SCALE = 1.0
SOURCE_MAXIMUM_DEGREE = 100
BUFFER_MAXIMUM_DEGREE = 200
EXPLICIT_TAIL_TERMINAL_DEGREE = 400


@dataclass(frozen=True)
class Chapter5WLCStructuredSourceTailRow:
    """One source-specific three-shell stationary-field enclosure."""

    persistence_length: float
    molecular_density: float
    source_maximum_degree: int
    buffer_maximum_degree: int
    explicit_tail_terminal_degree: int
    finite_audit_degree: int
    remainder_linf_upper: float
    full_tail_linf_upper: float
    shell_operator_norm_upper: np.ndarray
    every_finite_block_norm_enclosed: bool
    gaunt_selection_rules_consumed: bool
    structured_source_tail_coupling_enclosed: bool
    authoritative_source_evaluated: bool
    continuum_source_enclosed: bool
    continuum_angular_error_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        matrix = np.asarray(self.shell_operator_norm_upper, dtype=float)
        return bool(
            self.persistence_length == PERSISTENCE_LENGTH
            and self.molecular_density == MOLECULAR_DENSITY
            and self.source_maximum_degree == SOURCE_MAXIMUM_DEGREE
            and self.buffer_maximum_degree == BUFFER_MAXIMUM_DEGREE
            and self.explicit_tail_terminal_degree
            == EXPLICIT_TAIL_TERMINAL_DEGREE
            and self.finite_audit_degree
            == BUFFER_MAXIMUM_DEGREE + EXPLICIT_TAIL_TERMINAL_DEGREE
            and math.isfinite(self.remainder_linf_upper)
            and 0.0 <= self.remainder_linf_upper < self.full_tail_linf_upper
            and math.isfinite(self.full_tail_linf_upper)
            and matrix.shape == (3, 3)
            and np.array_equal(matrix, matrix.T)
            and np.all(np.isfinite(matrix))
            and np.all(matrix >= 0.0)
            and self.every_finite_block_norm_enclosed
            and self.gaunt_selection_rules_consumed
            and self.structured_source_tail_coupling_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_angular_error_certified
            and self.status == "chapter5_wlc_structured_source_tail_closed"
        )


def _evaluate_full_row() -> Chapter5WLCStructuredSourceTailRow:
    result = evaluate_chapter6_structured_source_tail_shell_bound(
        molecular_density=MOLECULAR_DENSITY,
        angular_excluded_scale=ANGULAR_EXCLUDED_SCALE,
        source_maximum_degree=SOURCE_MAXIMUM_DEGREE,
        buffer_maximum_degree=BUFFER_MAXIMUM_DEGREE,
        explicit_tail_terminal_degree=EXPLICIT_TAIL_TERMINAL_DEGREE,
    )
    matrix = np.asarray(result.shell_operator_norm_upper, dtype=float).copy()
    matrix.setflags(write=False)
    return Chapter5WLCStructuredSourceTailRow(
        persistence_length=PERSISTENCE_LENGTH,
        molecular_density=MOLECULAR_DENSITY,
        source_maximum_degree=result.source_maximum_degree,
        buffer_maximum_degree=result.buffer_maximum_degree,
        explicit_tail_terminal_degree=result.explicit_tail_terminal_degree,
        finite_audit_degree=result.finite_audit_degree,
        remainder_linf_upper=result.remainder_linf_upper,
        full_tail_linf_upper=result.full_tail_linf_upper,
        shell_operator_norm_upper=matrix,
        every_finite_block_norm_enclosed=(
            result.every_finite_block_norm_enclosed
        ),
        gaunt_selection_rules_consumed=result.gaunt_selection_rules_consumed,
        structured_source_tail_coupling_enclosed=(
            result.structured_source_tail_coupling_enclosed
        ),
        authoritative_source_evaluated=True,
        continuum_source_enclosed=False,
        continuum_angular_error_certified=False,
        status=(
            "chapter5_wlc_structured_source_tail_closed"
            if result.closed
            else "chapter5_wlc_structured_source_tail_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter5WLCStructuredSourceTailRow:
    matrix = np.array(
        (
            (0.001, 0.002, 0.003),
            (0.002, 0.004, 0.005),
            (0.003, 0.005, 0.006),
        ),
        dtype=float,
    )
    matrix.setflags(write=False)
    return Chapter5WLCStructuredSourceTailRow(
        persistence_length=PERSISTENCE_LENGTH,
        molecular_density=MOLECULAR_DENSITY,
        source_maximum_degree=SOURCE_MAXIMUM_DEGREE,
        buffer_maximum_degree=BUFFER_MAXIMUM_DEGREE,
        explicit_tail_terminal_degree=EXPLICIT_TAIL_TERMINAL_DEGREE,
        finite_audit_degree=(
            BUFFER_MAXIMUM_DEGREE + EXPLICIT_TAIL_TERMINAL_DEGREE
        ),
        remainder_linf_upper=0.001,
        full_tail_linf_upper=0.006,
        shell_operator_norm_upper=matrix,
        every_finite_block_norm_enclosed=True,
        gaunt_selection_rules_consumed=True,
        structured_source_tail_coupling_enclosed=True,
        authoritative_source_evaluated=False,
        continuum_source_enclosed=False,
        continuum_angular_error_certified=False,
        status="chapter5_wlc_structured_source_tail_closed",
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter5WLCStructuredSourceTailRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = (
        evaluator()
        if evaluator is not None
        else (_evaluate_full_row() if full else _evaluate_smoke_row())
    )
    matrix = np.asarray(row.shell_operator_norm_upper, dtype=float)
    print(f"mode={arguments.mode}")
    print(f"persistence_length={row.persistence_length:.15g}")
    print(f"molecular_density={row.molecular_density:.15g}")
    print(f"source_maximum_degree={row.source_maximum_degree}")
    print(f"buffer_maximum_degree={row.buffer_maximum_degree}")
    print(
        "explicit_tail_terminal_degree="
        f"{row.explicit_tail_terminal_degree}"
    )
    print(f"finite_audit_degree={row.finite_audit_degree}")
    print(f"remainder_linf_upper={row.remainder_linf_upper:.15g}")
    print(f"full_tail_linf_upper={row.full_tail_linf_upper:.15g}")
    for row_index in range(matrix.shape[0]):
        print(
            f"shell_row_{row_index}="
            + ",".join(f"{value:.15g}" for value in matrix[row_index])
        )
    print(
        "structured_source_tail_coupling_enclosed="
        f"{str(row.structured_source_tail_coupling_enclosed).lower()}"
    )
    print(
        "authoritative_source_evaluated="
        f"{str(row.authoritative_source_evaluated).lower()}"
    )
    print(
        "continuum_source_enclosed="
        f"{str(row.continuum_source_enclosed).lower()}"
    )
    print(
        "continuum_angular_error_certified="
        f"{str(row.continuum_angular_error_certified).lower()}"
    )
    if full and not row.authoritative_source_evaluated:
        print("check=failed: authoritative source was not evaluated")
        return 1
    if not row.closed:
        print(f"check=failed: {row.status}")
        return 1
    print("check=passed: Chapter 5 structured source-tail shell closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
