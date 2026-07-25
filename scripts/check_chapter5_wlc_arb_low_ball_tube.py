#!/usr/bin/env python3
"""Check a source-bound interval cover of the Chapter 5 P2--P8 ball."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any

from chromonic.chapter5_wlc_arb_low_ball import (
    evaluate_chapter5_wlc_arb_low_ball_tube,
    evaluate_chapter5_wlc_low_ball_variation_target,
)

try:
    from scripts.check_chapter5_wlc_arb_low_ball import (
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_arb_low_ball import (  # type: ignore[no-redef]
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )
    from check_chapter5_wlc_arb_p2_l400 import (  # type: ignore[no-redef]
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )


@dataclass(frozen=True)
class Chapter5WLCArbLowBallTubeReport:
    target_molecular_density: float
    physical_energy_radius: float
    low_response_variation_budget: float
    maximum_uniform_fourth_response: float
    initial_counts: tuple[int, int, int, int]
    maximum_depth: int
    initial_retained_box_count: int
    retained_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    maximum_total_frobenius_upper: float
    maximum_quadratic_tensor_eigenvalue: float
    source_context_closed: bool
    target_directed_rounding_closed: bool
    cover_ledger_closed: bool
    every_retained_leaf_enclosed: bool
    aggregate_length_tail_enclosed: bool
    finite_p2468_ball_certified: bool
    authoritative_source_evaluated: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_context_closed
            and self.target_directed_rounding_closed
            and self.cover_ledger_closed
            and self.every_retained_leaf_enclosed
            and self.aggregate_length_tail_enclosed
            and self.failed_leaf_count == 0
            and self.maximum_quadratic_tensor_eigenvalue
            < self.maximum_uniform_fourth_response
            and self.finite_p2468_ball_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter5_wlc_arb_low_ball_tube_closed"
        )


def assemble_chapter5_wlc_arb_low_ball_tube_report(
    *,
    target_molecular_density: float,
    source_context_closed: bool,
    maximum_uniform_fourth_response: float,
    low_response_variation_budget: float,
    target_directed_rounding_closed: bool,
    tube: Any,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCArbLowBallTubeReport:
    """Promote only a complete source-bound cover, preserving claim limits."""

    finite = bool(
        source_context_closed
        and target_directed_rounding_closed
        and getattr(tube, "closed", False)
        and getattr(tube, "p2468_ball_tensor_tube_enclosed", False)
        and not getattr(tube, "failed_leaves", ())
        and getattr(tube, "maximum_quadratic_tensor_eigenvalue", math.inf)
        < maximum_uniform_fourth_response
    )
    return Chapter5WLCArbLowBallTubeReport(
        target_molecular_density=float(target_molecular_density),
        physical_energy_radius=float(tube.physical_energy_radius),
        low_response_variation_budget=float(low_response_variation_budget),
        maximum_uniform_fourth_response=float(maximum_uniform_fourth_response),
        initial_counts=tuple(tube.initial_counts),
        maximum_depth=int(tube.maximum_depth),
        initial_retained_box_count=int(tube.initial_retained_box_count),
        retained_leaf_count=int(tube.retained_leaf_count),
        failed_leaf_count=len(tube.failed_leaves),
        failed_leaf_reasons=tuple(
            str(leaf.failure_reason) for leaf in tube.failed_leaves
        ),
        maximum_total_frobenius_upper=float(tube.maximum_total_frobenius_upper),
        maximum_quadratic_tensor_eigenvalue=float(
            tube.maximum_quadratic_tensor_eigenvalue
        ),
        source_context_closed=bool(source_context_closed),
        target_directed_rounding_closed=bool(target_directed_rounding_closed),
        cover_ledger_closed=bool(tube.cover_ledger_closed),
        every_retained_leaf_enclosed=bool(tube.every_retained_leaf_enclosed),
        aggregate_length_tail_enclosed=bool(tube.aggregate_length_tail_enclosed),
        finite_p2468_ball_certified=finite,
        authoritative_source_evaluated=bool(authoritative_source_evaluated),
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_arb_low_ball_tube_closed"
            if finite
            else "chapter5_wlc_arb_low_ball_tube_open"
        ),
    )


def _evaluate_full_report(
    *,
    exact_infinite_length: bool = False,
    initial_counts: tuple[int, int, int, int] = (1, 1, 1, 1),
    maximum_depth: int = 0,
    lambda_domain_radius: float = 0.01,
) -> Chapter5WLCArbLowBallTubeReport:
    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        exact_infinite_length=exact_infinite_length,
    )
    target = evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
    )
    tube = evaluate_chapter5_wlc_arb_low_ball_tube(
        context,
        mixed_fourth_tensor_target=target.maximum_uniform_fourth_response,
        quadratic_tensor_ceiling=target.maximum_uniform_fourth_response,
        initial_counts=initial_counts,
        maximum_depth=maximum_depth,
        lambda_domain_radius=lambda_domain_radius,
        exact_infinite_length=exact_infinite_length,
    )
    return assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=context.target_molecular_density,
        source_context_closed=context.closed,
        maximum_uniform_fourth_response=(target.maximum_uniform_fourth_response),
        low_response_variation_budget=target.low_response_variation_budget,
        target_directed_rounding_closed=target.directed_rounding_closed,
        tube=tube,
        authoritative_source_evaluated=True,
    )


def _evaluate_smoke_report() -> Chapter5WLCArbLowBallTubeReport:
    tube = SimpleNamespace(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        initial_counts=(1, 1, 1, 1),
        maximum_depth=0,
        initial_retained_box_count=1,
        retained_leaf_count=1,
        failed_leaves=(),
        maximum_total_frobenius_upper=4.0,
        maximum_quadratic_tensor_eigenvalue=5.0,
        cover_ledger_closed=True,
        every_retained_leaf_enclosed=True,
        aggregate_length_tail_enclosed=True,
        p2468_ball_tensor_tube_enclosed=True,
        closed=True,
    )
    target = evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
    )
    return assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=2.365513476625477,
        source_context_closed=True,
        maximum_uniform_fourth_response=(target.maximum_uniform_fourth_response),
        low_response_variation_budget=target.low_response_variation_budget,
        target_directed_rounding_closed=target.directed_rounding_closed,
        tube=tube,
        authoritative_source_evaluated=False,
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    def counts(value: str) -> tuple[int, int, int, int]:
        try:
            parsed = tuple(int(item) for item in value.split(","))
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "initial counts must be four comma-separated integers"
            ) from error
        if len(parsed) != 4 or any(item <= 0 for item in parsed):
            raise argparse.ArgumentTypeError(
                "initial counts must be four positive integers"
            )
        return parsed  # type: ignore[return-value]

    def nonnegative_integer(value: str) -> int:
        parsed = int(value)
        if parsed < 0:
            raise argparse.ArgumentTypeError(
                "maximum depth must be nonnegative"
            )
        return parsed

    def positive_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed) or parsed <= 0.0:
            raise argparse.ArgumentTypeError(
                "lambda domain radius must be positive"
            )
        return parsed

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--exact-infinite-length", action="store_true")
    parser.add_argument(
        "--initial-counts",
        type=counts,
        default=(1, 1, 1, 1),
    )
    parser.add_argument(
        "--maximum-depth",
        type=nonnegative_integer,
        default=0,
    )
    parser.add_argument(
        "--lambda-domain-radius",
        type=positive_float,
        default=0.01,
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter5WLCArbLowBallTubeReport] | None = None,
) -> int:
    arguments = _arguments(argv)
    try:
        if evaluator is not None:
            report = evaluator()
        elif arguments.mode == "full":
            report = _evaluate_full_report(
                exact_infinite_length=arguments.exact_infinite_length,
                initial_counts=arguments.initial_counts,
                maximum_depth=arguments.maximum_depth,
                lambda_domain_radius=arguments.lambda_domain_radius,
            )
        else:
            report = _evaluate_smoke_report()
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"check=failed: {error}")
        return 1
    expected_authoritative = arguments.mode == "full" and evaluator is None
    print(f"mode={arguments.mode}")
    print(
        "exact_infinite_length="
        f"{str(arguments.exact_infinite_length).lower()}"
    )
    print(
        "initial_counts="
        + ",".join(str(value) for value in report.initial_counts)
    )
    print(f"maximum_depth={report.maximum_depth}")
    print(f"target_molecular_density={report.target_molecular_density:.15g}")
    print(f"physical_energy_radius={report.physical_energy_radius:.15g}")
    print(
        "maximum_uniform_fourth_response="
        f"{report.maximum_uniform_fourth_response:.15g}"
    )
    print(f"retained_leaf_count={report.retained_leaf_count}")
    print(f"failed_leaf_count={report.failed_leaf_count}")
    for index, reason in enumerate(report.failed_leaf_reasons):
        print(f"failed_leaf_{index}_reason={reason}")
    print(
        "maximum_quadratic_tensor_eigenvalue="
        f"{report.maximum_quadratic_tensor_eigenvalue:.15g}"
    )
    print(
        "finite_p2468_ball_certified="
        f"{str(report.finite_p2468_ball_certified).lower()}"
    )
    print(
        "authoritative_source_evaluated="
        f"{str(report.authoritative_source_evaluated).lower()}"
    )
    print(
        "continuum_source_enclosed=" f"{str(report.continuum_source_enclosed).lower()}"
    )
    print("continuum_coercivity=" f"{str(report.continuum_coercivity).lower()}")
    if not report.closed or (
        expected_authoritative and not report.authoritative_source_evaluated
    ):
        print(f"check=failed: {report.status}")
        return 1
    print("check=passed: Chapter 5 P2--P8 ball tube enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
