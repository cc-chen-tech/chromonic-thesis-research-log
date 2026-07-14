#!/usr/bin/env python3
"""Check harmonic-Galerkin reduced-resolvent path evidence."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

import numpy as np

from chromonic.chapter5_wlc_harmonic_galerkin_resolvent import (
    chapter5_wlc_harmonic_galerkin_evidence_status,
    chapter5_wlc_continuum_harmonic_resolvent,
    evaluate_chapter5_wlc_harmonic_galerkin_path,
    evaluate_chapter5_wlc_harmonic_galerkin_resolvent,
    harmonic_galerkin_path_degree,
)


_ALPHAS = (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
_FIXED_RATIOS = (2.0, 3.0, 4.0, 6.0)


def _expected_rows():
    rows = []
    for ratio in _FIXED_RATIOS:
        for alpha in _ALPHAS:
            rows.append(
                (f"fixed_C={ratio:g}", alpha, ratio, harmonic_galerkin_path_degree(alpha, ratio))
            )
    for alpha in _ALPHAS:
        ratio = float(np.sqrt(np.log(alpha)))
        rows.append(
            (
                "growing_C=sqrt(log(alpha))",
                alpha,
                ratio,
                harmonic_galerkin_path_degree(alpha, ratio),
            )
        )
    return tuple(rows)


def _path_closed(path, evidence_status_evaluator) -> bool:
    if (
        path.evidence_label != "path_evidence"
        or path.nonlinear_wlc_status != "nonlinear_wlc_comparison_open"
        or path.status != "path_evidence_closed"
        or len(path.rows) != len(_expected_rows())
    ):
        return False
    for row, expected in zip(path.rows, _expected_rows()):
        comparison = row.comparison
        result = row.comparison.upper
        actual = (
            row.path_label,
            row.localization_parameter,
            row.cutoff_ratio,
            row.maximum_degree,
        )
        values = (
            result.top_two_spacing,
            result.dominant_projection_squared,
            result.reduced_resolvent_constant,
            result.harmonic_resolvent_ratio,
            comparison.tolerance,
            comparison.matrix_difference,
            comparison.spacing_difference,
            comparison.projection_difference,
            comparison.reduced_resolvent_difference,
        )
        differences = values[5:]
        lower = comparison.lower
        upper = comparison.upper
        recomputed_differences = (
            float(
                np.linalg.norm(
                    np.asarray(lower.theta_squared_matrix)
                    - np.asarray(upper.theta_squared_matrix)
                )
            ),
            abs(lower.top_two_spacing - upper.top_two_spacing),
            abs(
                lower.dominant_projection_squared
                - upper.dominant_projection_squared
            ),
            abs(
                lower.reduced_resolvent_constant
                - upper.reduced_resolvent_constant
            ),
        )
        stored_differences = (
            comparison.matrix_difference,
            comparison.spacing_difference,
            comparison.projection_difference,
            comparison.reduced_resolvent_difference,
        )
        comparison_tolerance = float(
            1024.0
            * np.finfo(float).eps
            * max(1.0, *recomputed_differences, *stored_differences)
        )
        expected_lower_order = max(64, 2 * (row.maximum_degree + 1))
        expected_upper_order = 2 * expected_lower_order
        if (
            actual != expected
            or comparison.localization_parameter != row.localization_parameter
            or comparison.maximum_degree != row.maximum_degree
            or comparison.lower_quadrature_points
            != lower.quadrature_points
            or comparison.upper_quadrature_points
            != upper.quadrature_points
            or comparison.upper_quadrature_points
            <= comparison.lower_quadrature_points
            or comparison.lower_quadrature_points != expected_lower_order
            or comparison.upper_quadrature_points != expected_upper_order
            or comparison.tolerance != 1.0e-8
            or lower.localization_parameter != row.localization_parameter
            or upper.localization_parameter != row.localization_parameter
            or lower.maximum_degree != row.maximum_degree
            or upper.maximum_degree != row.maximum_degree
            or row.status != "closed"
            or comparison.status != "closed"
            or not all(np.isfinite(value) for value in values)
            or not all(np.isfinite(value) for value in recomputed_differences)
            or comparison.tolerance <= 0.0
            or any(value > comparison.tolerance for value in differences)
            or any(
                abs(stored - recomputed) > comparison_tolerance
                for stored, recomputed in zip(
                    stored_differences,
                    recomputed_differences,
                )
            )
            or evidence_status_evaluator(comparison.lower) != "closed"
            or evidence_status_evaluator(comparison.upper) != "closed"
        ):
            return False
    return True


def main(
    argv: Sequence[str] | None = None,
    *,
    path_evaluator: Callable[..., object] = (
        evaluate_chapter5_wlc_harmonic_galerkin_path
    ),
    evidence_status_evaluator: Callable[[object], str] = (
        chapter5_wlc_harmonic_galerkin_evidence_status
    ),
) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    mode = parser.parse_args(argv).mode
    if mode == "smoke":
        continuum = chapter5_wlc_continuum_harmonic_resolvent()
        finite = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(10.0, 8, 96)
        print("mode=smoke")
        print(
            f"continuum_kappa={continuum.reduced_resolvent_constant:.12g} "
            f"finite_kappa={finite.reduced_resolvent_constant:.12g}"
        )
        print("full_path_scan=SKIPPED/NOT RUN")
        print("status=not_run")
        if (
            continuum.status != "closed"
            or continuum.evidence_label != "continuum_harmonic_theorem"
            or evidence_status_evaluator(finite) != "closed"
        ):
            print("check=failed: smoke validation not closed")
            return 1
        print("check=passed: smoke validation only")
        return 0

    path = path_evaluator(
        localization_parameters=_ALPHAS,
        fixed_ratios=_FIXED_RATIOS,
        include_growing_path=True,
        quadrature_tolerance=1.0e-8,
    )
    print("mode=full")
    print("path alpha C L scaled_gap p_d2 kappa_R harmonic_ratio quadrature_status")
    for row in path.rows:
        result = row.comparison.upper
        print(
            f"{row.path_label} {row.localization_parameter:.12g} "
            f"{row.cutoff_ratio:.12g} {row.maximum_degree:d} "
            f"{result.top_two_spacing/(2*row.localization_parameter):.12g} "
            f"{result.dominant_projection_squared:.12g} "
            f"{result.reduced_resolvent_constant:.12g} "
            f"{result.harmonic_resolvent_ratio:.12g} {row.status}"
        )
    print("evidence_label=path_evidence")
    print("nonlinear_wlc_status=nonlinear_wlc_comparison_open")
    if not _path_closed(path, evidence_status_evaluator):
        print("check=failed: status=not_closed")
        return 1
    print("check=passed: finite harmonic Galerkin path evidence closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
