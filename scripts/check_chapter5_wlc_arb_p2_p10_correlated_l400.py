#!/usr/bin/env python3
"""Evaluate the first real low/high angular response at the L400 source.

The full mode certifies one tensor entry, ``D_P10 D_P2^3 F``.  It is a
diagnostic bridge toward the uniform high-mode tensor bound required by the
continuum angular certificate; it is deliberately not promoted to such a
bound.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path

from chromonic.chapter5_wlc import even_legendre_gaunt_slice
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_source_correlated_one_high_jet,
)
from chromonic.odf import onsager_legendre_eigenvalue

try:
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LENGTH_CUTOFF,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
    )
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_p2_l400 import (
        LENGTH_CUTOFF,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )


COMMON_DEGREE = 2
HIGH_DEGREE = 10
GAUNT_QUADRATURE_POINTS = 832


@dataclass(frozen=True)
class Chapter5WLCArbP2P10CorrelatedL400Bundle:
    maximum_degree: int
    common_degree: int
    high_degree: int
    precision_bits: int
    normalized_one_high_lower: float
    normalized_one_high_upper: float
    normalized_one_high_abs_upper: float
    authoritative_source_evaluated: bool
    fixed_mass_common_path_certified: bool
    one_high_response_certified: bool
    uniform_high_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _evaluate_smoke_bundle() -> Chapter5WLCArbP2P10CorrelatedL400Bundle:
    return Chapter5WLCArbP2P10CorrelatedL400Bundle(
        maximum_degree=MAXIMUM_DEGREE,
        common_degree=COMMON_DEGREE,
        high_degree=HIGH_DEGREE,
        precision_bits=PRECISION_BITS,
        normalized_one_high_lower=math.nan,
        normalized_one_high_upper=math.nan,
        normalized_one_high_abs_upper=math.inf,
        authoritative_source_evaluated=False,
        fixed_mass_common_path_certified=False,
        one_high_response_certified=False,
        uniform_high_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="l400_p2_p10_correlated_response_not_evaluated",
    )


def _evaluate_full_bundle(
    source_cache: Path = DEFAULT_SOURCE_CACHE,
) -> Chapter5WLCArbP2P10CorrelatedL400Bundle:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if not source_cache.exists():
        raise RuntimeError(
            "authoritative L400 source cache is missing; run "
            "run_chapter5_wlc_quartic_directions_l400.py first"
        )
    source = _load_source_cache(source_cache)
    common_weight = float(source.interaction_weights[0])
    high_weight = float(
        -2.0
        * source.molecular_density
        * onsager_legendre_eigenvalue(HIGH_DEGREE)
    )
    high_gaunt = even_legendre_gaunt_slice(
        maximum_degree=MAXIMUM_DEGREE,
        direction_degree=HIGH_DEGREE,
        quadrature_points=GAUNT_QUADRATURE_POINTS,
    )
    fixed_mass = evaluate_chapter6_arb_fixed_mass_p2_jet(
        generator=source.generator,
        p2_gaunt_matrix=source.gaunt_top4[0],
        interaction_weight=common_weight,
        lambda_effective=source.lambda_effective,
        activity_prefactor=1.0,
        target_molecular_density=source.molecular_density,
        spectral_gap_lower=source.spectral_gap_lower,
        length_cutoff=LENGTH_CUTOFF,
        precision_bits=PRECISION_BITS,
    )
    response = evaluate_chapter6_arb_source_correlated_one_high_jet(
        generator=source.generator,
        common_gaunt_matrix=source.gaunt_top4[0],
        common_interaction_weight=common_weight,
        high_gaunt_matrix=high_gaunt,
        high_interaction_weight=high_weight,
        fixed_mass_jet=fixed_mass,
        activity_prefactor=1.0,
        target_molecular_density=source.molecular_density,
        spectral_gap_lower=source.spectral_gap_lower,
        precision_bits=PRECISION_BITS,
    )
    ball = response.normalized_one_high_third_derivative_ball
    lower = math.nextafter(float(ball.lower()), -math.inf)
    upper = math.nextafter(float(ball.upper()), math.inf)
    one_high = bool(
        fixed_mass.closed
        and response.closed
        and math.isfinite(lower)
        and math.isfinite(upper)
        and lower <= upper
    )
    return Chapter5WLCArbP2P10CorrelatedL400Bundle(
        maximum_degree=MAXIMUM_DEGREE,
        common_degree=COMMON_DEGREE,
        high_degree=HIGH_DEGREE,
        precision_bits=PRECISION_BITS,
        normalized_one_high_lower=lower,
        normalized_one_high_upper=upper,
        normalized_one_high_abs_upper=max(abs(lower), abs(upper)),
        authoritative_source_evaluated=True,
        fixed_mass_common_path_certified=fixed_mass.closed,
        one_high_response_certified=one_high,
        uniform_high_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "l400_p2_p10_correlated_response_closed_uniform_high_tensor_open"
            if one_high
            else "l400_p2_p10_correlated_response_open"
        ),
    )


def _print_bundle(bundle: Chapter5WLCArbP2P10CorrelatedL400Bundle) -> None:
    print(f"maximum_degree={bundle.maximum_degree}")
    print(f"common_mode=P{bundle.common_degree}")
    print(f"high_mode=P{bundle.high_degree}")
    print(f"precision_bits={bundle.precision_bits}")
    print(
        "normalized_one_high_interval="
        f"[{bundle.normalized_one_high_lower:.12g},"
        f"{bundle.normalized_one_high_upper:.12g}]"
    )
    print(
        "normalized_one_high_abs_upper="
        f"{bundle.normalized_one_high_abs_upper:.12g}"
    )
    for name in (
        "authoritative_source_evaluated",
        "fixed_mass_common_path_certified",
        "one_high_response_certified",
        "uniform_high_tensor_certified",
        "continuum_source_enclosed",
        "continuum_coercivity",
    ):
        print(f"{name}={str(getattr(bundle, name)).lower()}")
    print(f"status={bundle.status}")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--source-cache",
        type=Path,
        default=DEFAULT_SOURCE_CACHE,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    if arguments.mode == "full":
        bundle = _evaluate_full_bundle(arguments.source_cache)
    else:
        bundle = _evaluate_smoke_bundle()
    _print_bundle(bundle)
    return 0 if arguments.mode == "smoke" or bundle.one_high_response_certified else 1


if __name__ == "__main__":
    raise SystemExit(main())
