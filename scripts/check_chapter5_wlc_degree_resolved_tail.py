#!/usr/bin/env python3
"""Enclose explicit degree-resolved full-sphere WLC response shells."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

from chromonic.chapter5_wlc_degree_resolved_tail import (
    Chapter5WLCDegreeShellResponse,
    assemble_chapter5_wlc_degree_shell_from_atlas,
    chapter5_wlc_degree_shell_quadrature_requirements,
)
try:
    from scripts.check_chapter5_wlc_arb_full_sphere_finite import (
        Chapter5WLCArbFiniteEvaluationProvenance,
        evaluate_chapter5_wlc_arb_finite_source_configuration,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_full_sphere_finite import (
        Chapter5WLCArbFiniteEvaluationProvenance,
        evaluate_chapter5_wlc_arb_finite_source_configuration,
    )


CHAPTER5_DEGREE_TAIL_FIRST_EXPLICIT_DEGREE = 14
CHAPTER5_DEGREE_TAIL_DEFAULT_MAXIMUM_EXPLICIT_DEGREE = 16
CHAPTER5_DEGREE_TAIL_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter5WLCDegreeResolvedFiniteEvidence:
    """Complete finite-band evidence without continuum promotion."""

    provenance: Chapter5WLCArbFiniteEvaluationProvenance
    finite_source_closed: bool
    first_explicit_degree: int
    maximum_explicit_degree: int
    shell_degrees: tuple[int, ...]
    shells: tuple[Chapter5WLCDegreeShellResponse, ...]
    finite_shells_enclosed: bool
    source_rectangle_transferred: bool
    remote_tail_enclosed: bool
    continuum_goldstone_quotient: bool
    continuum_coercivity: bool
    status: str

    @property
    def inventory_closed(self) -> bool:
        expected_degrees = tuple(
            range(
                self.first_explicit_degree,
                self.maximum_explicit_degree + 1,
                2,
            )
        )
        return bool(
            self.provenance.closed
            and self.finite_source_closed
            and self.first_explicit_degree == 14
            and self.maximum_explicit_degree >= self.first_explicit_degree
            and self.maximum_explicit_degree % 2 == 0
            and self.provenance.requested_maximum_degree
            == self.maximum_explicit_degree
            and self.provenance.represented_maximum_degree
            == self.maximum_explicit_degree
            and self.shell_degrees == expected_degrees
            and tuple(shell.shell_degree for shell in self.shells)
            == expected_degrees
            and len(self.shells) == len(expected_degrees)
            and all(
                shell.closed
                and shell.requested_maximum_degree
                == self.maximum_explicit_degree
                and shell.represented_maximum_degree
                == self.maximum_explicit_degree
                and shell.polar_quadrature_order
                == self.provenance.polar_quadrature_order
                and shell.azimuthal_quadrature_order
                == self.provenance.azimuthal_quadrature_order
                and shell.precision_bits == self.provenance.precision_bits
                and shell.source_signature
                == self.provenance.source_cache_signature
                and shell.evaluator_signature
                == self.provenance.evaluator_signature
                and not shell.source_rectangle_transferred
                for shell in self.shells
            )
            and self.finite_shells_enclosed
            and self.status
            == "chapter5_wlc_degree_resolved_finite_shells_enclosed"
        )

    @property
    def claim_boundary_closed(self) -> bool:
        return bool(
            not self.source_rectangle_transferred
            and not self.remote_tail_enclosed
            and not self.continuum_goldstone_quotient
            and not self.continuum_coercivity
        )

    @property
    def closed(self) -> bool:
        return bool(self.inventory_closed and self.claim_boundary_closed)


def evaluate_chapter5_wlc_degree_resolved_finite_evidence(
    maximum_explicit_degree: int,
) -> Chapter5WLCDegreeResolvedFiniteEvidence:
    """Evaluate every explicit shell from degree 14 to the requested cutoff."""

    if isinstance(maximum_explicit_degree, bool) or not isinstance(
        maximum_explicit_degree,
        int,
    ):
        raise TypeError("maximum_explicit_degree must be an even integer")
    maximum = int(maximum_explicit_degree)
    if maximum < CHAPTER5_DEGREE_TAIL_FIRST_EXPLICIT_DEGREE or maximum % 2:
        raise ValueError(
            "maximum_explicit_degree must be even and at least 14"
        )
    polar, azimuthal = chapter5_wlc_degree_shell_quadrature_requirements(
        maximum
    )
    source = evaluate_chapter5_wlc_arb_finite_source_configuration(
        maximum_degree=maximum,
        polar_quadrature_order=polar,
        azimuthal_quadrature_order=azimuthal,
        precision_bits=CHAPTER5_DEGREE_TAIL_PRECISION_BITS,
    )
    degrees = tuple(
        range(
            CHAPTER5_DEGREE_TAIL_FIRST_EXPLICIT_DEGREE,
            maximum + 1,
            2,
        )
    )
    shells = tuple(
        assemble_chapter5_wlc_degree_shell_from_atlas(
            atlas=source.atlas,
            mode_degrees=source.mode_degrees,
            shell_degree=degree,
            requested_maximum_degree=maximum,
            represented_maximum_degree=(
                source.provenance.represented_maximum_degree
            ),
            polar_quadrature_order=(
                source.provenance.polar_quadrature_order
            ),
            azimuthal_quadrature_order=(
                source.provenance.azimuthal_quadrature_order
            ),
            precision_bits=source.provenance.precision_bits,
            source_signature=source.provenance.source_cache_signature,
            evaluator_signature=source.provenance.evaluator_signature,
        )
        for degree in degrees
    )
    enclosed = bool(all(shell.closed for shell in shells))
    return Chapter5WLCDegreeResolvedFiniteEvidence(
        provenance=source.provenance,
        finite_source_closed=source.closed,
        first_explicit_degree=CHAPTER5_DEGREE_TAIL_FIRST_EXPLICIT_DEGREE,
        maximum_explicit_degree=maximum,
        shell_degrees=degrees,
        shells=shells,
        finite_shells_enclosed=enclosed,
        source_rectangle_transferred=False,
        remote_tail_enclosed=False,
        continuum_goldstone_quotient=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_degree_resolved_finite_shells_enclosed"
            if enclosed
            else "chapter5_wlc_degree_resolved_finite_shells_open"
        ),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full",), default="full")
    parser.add_argument(
        "--maximum-explicit-degree",
        type=int,
        default=CHAPTER5_DEGREE_TAIL_DEFAULT_MAXIMUM_EXPLICIT_DEGREE,
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    evidence_evaluator: Callable[
        [int],
        Chapter5WLCDegreeResolvedFiniteEvidence,
    ] = evaluate_chapter5_wlc_degree_resolved_finite_evidence,
) -> int:
    arguments = _parser().parse_args(argv)
    try:
        evidence = evidence_evaluator(arguments.maximum_explicit_degree)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=finite_shell_evaluation")
        print("check=failed: finite degree-resolved shells could not be evaluated")
        return 1

    for shell in evidence.shells:
        for response in shell.signed_order_responses:
            print(
                f"shell_degree={shell.shell_degree:d} "
                f"m={response.signed_order:+d} "
                f"diagonal_lower={response.diagonal_response_lower:.12g} "
                f"diagonal_upper={response.diagonal_response_upper:.12g} "
                f"interval_radius={response.interval_radius:.12g} "
                f"closed={str(response.response_ball_closed).lower()}"
            )
        print(
            f"shell_degree={shell.shell_degree:d} "
            f"center_trace_upper={shell.center_trace_upper:.15g} "
            f"maximum_interval_radius={shell.maximum_interval_radius:.12g} "
            f"closed={str(shell.closed).lower()}"
        )
    provenance = evidence.provenance
    print(f"first_explicit_degree={evidence.first_explicit_degree:d}")
    print(f"maximum_explicit_degree={evidence.maximum_explicit_degree:d}")
    print(
        "shell_degrees="
        + ",".join(str(value) for value in evidence.shell_degrees)
    )
    print(
        f"requested_maximum_degree={provenance.requested_maximum_degree:d}"
    )
    print(
        f"represented_maximum_degree={provenance.represented_maximum_degree:d}"
    )
    print(f"polar_quadrature_order={provenance.polar_quadrature_order:d}")
    print(
        "azimuthal_quadrature_order="
        f"{provenance.azimuthal_quadrature_order:d}"
    )
    print(f"precision_bits={provenance.precision_bits:d}")
    print(f"source_signature={provenance.source_cache_signature}")
    print(f"evaluator_signature={provenance.evaluator_signature}")
    print(
        f"finite_source_closed={str(evidence.finite_source_closed).lower()}"
    )
    print(
        "finite_shells_enclosed="
        f"{str(evidence.finite_shells_enclosed).lower()}"
    )
    print(
        "source_rectangle_transferred="
        f"{str(evidence.source_rectangle_transferred).lower()}"
    )
    print(
        f"remote_tail_enclosed={str(evidence.remote_tail_enclosed).lower()}"
    )
    print(
        "continuum_goldstone_quotient="
        f"{str(evidence.continuum_goldstone_quotient).lower()}"
    )
    print(
        f"continuum_coercivity={str(evidence.continuum_coercivity).lower()}"
    )
    finite_inventory_closed = bool(
        evidence.inventory_closed
        and evidence.maximum_explicit_degree
        == arguments.maximum_explicit_degree
    )
    if not finite_inventory_closed:
        print("first_failed_gate=finite_shell_inventory")
        print("check=failed: finite shell evidence is incomplete or inconsistent")
        return 1
    if not evidence.claim_boundary_closed:
        print("first_failed_gate=claim_boundary")
        print("check=failed: finite shells were promoted beyond their evidence")
        return 1
    if not evidence.closed or not math.isfinite(
        math.fsum(shell.center_trace_upper for shell in evidence.shells)
    ):
        print("first_failed_gate=finite_shell_summary")
        print("check=failed: finite shell summary stayed open")
        return 1
    print("check=passed: finite degree-resolved shells enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
