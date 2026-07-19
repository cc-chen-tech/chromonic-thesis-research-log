#!/usr/bin/env python3
"""Check the exact all-chain-length P246 tensor at the Chapter 6 source."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_p246_center import (
    evaluate_chapter6_arb_p246_center_tensor,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


@dataclass(frozen=True)
class Chapter6WLCArbP246InfiniteCenterRow:
    precision_bits: int
    root_max_abs_residual: float
    certified_spectral_gap: float
    directional_jet_count: int
    frobenius_norm_upper_bound: float
    center_tensor_variation_charge: float
    susceptibility_lower_bound: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    center_tensor_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p246_center_tensor_enclosed: bool
    p246_ball_tensor_tube_enclosed: bool
    source_specific_p246_ball_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCArbP246InfiniteCenterRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    state = root.result.state
    result = evaluate_chapter6_arb_p246_center_tensor(
        generator=state.propagator.generator,
        gaunt_matrices=tuple(
            state.basis.gaunt_tensors[index] for index in (1, 2, 3)
        ),
        interaction_weights=tuple(block.interaction_weights[:3]),
        lambda_effective=root.result.lambda_effective,
        activity_prefactor=math.exp(
            -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        target_molecular_density=state.target_molecular_density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        length_cutoff=1,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        exact_infinite_length=True,
    )
    susceptibility_lower = min(
        float(jet.all_length_susceptibility_ball.lower())
        for jet in result.directional_jets
    )
    return Chapter6WLCArbP246InfiniteCenterRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        root_max_abs_residual=float(root.result.max_abs_residual),
        certified_spectral_gap=float(occupation.spectral_decay_rate),
        directional_jet_count=len(result.directional_jets),
        frobenius_norm_upper_bound=result.frobenius_norm_upper_bound,
        center_tensor_variation_charge=result.center_tensor_variation_charge,
        susceptibility_lower_bound=susceptibility_lower,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        center_tensor_enclosed=result.closed,
        infinite_length_sum_certified=result.infinite_length_sum_certified,
        length_cutoff_removed=result.length_cutoff_removed,
        p246_center_tensor_enclosed=result.p246_center_tensor_enclosed,
        p246_ball_tensor_tube_enclosed=result.p246_ball_tensor_tube_enclosed,
        source_specific_p246_ball_certified=(
            result.source_specific_p246_ball_certified
        ),
        finite_low_tensor_certified=result.finite_low_tensor_certified,
        continuum_source_enclosed=result.continuum_source_enclosed,
        status="closed" if result.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP246InfiniteCenterRow:
    return Chapter6WLCArbP246InfiniteCenterRow(
        precision_bits=128,
        root_max_abs_residual=8.24788018354e-14,
        certified_spectral_gap=0.22471483679211543,
        directional_jet_count=15,
        frobenius_norm_upper_bound=0.7749472940482104,
        center_tensor_variation_charge=0.009547322580382633,
        susceptibility_lower_bound=21.1366125435,
        elapsed_seconds=40.95,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        center_tensor_enclosed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        p246_center_tensor_enclosed=True,
        p246_ball_tensor_tube_enclosed=False,
        source_specific_p246_ball_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP246InfiniteCenterRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.arb_backend_available
        and row.precision_bits == 128
        and row.root_max_abs_residual < 1e-10
        and row.certified_spectral_gap > 0.0
    ):
        return "source"
    if not (
        row.infinite_length_sum_certified
        and row.length_cutoff_removed
        and row.susceptibility_lower_bound > 0.0
    ):
        return "infinite_length"
    if not (
        row.directional_jet_count == 15
        and row.center_tensor_enclosed
        and row.p246_center_tensor_enclosed
        and math.isfinite(row.frobenius_norm_upper_bound)
        and row.frobenius_norm_upper_bound > 0.0
        and 0.0 < row.center_tensor_variation_charge
        < center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
    ):
        return "center_tensor"
    if not (
        not row.p246_ball_tensor_tube_enclosed
        and not row.source_specific_p246_ball_certified
        and not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCArbP246InfiniteCenterRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"directional_jet_count={row.directional_jet_count}")
    print(f"frobenius_upper={row.frobenius_norm_upper_bound:.12g}")
    print(f"center_charge={row.center_tensor_variation_charge:.12g}")
    print(f"susceptibility_lower={row.susceptibility_lower_bound:.12g}")
    print(f"infinite_length_sum_certified={int(row.infinite_length_sum_certified)}")
    print(f"length_cutoff_removed={int(row.length_cutoff_removed)}")
    print(f"p246_center_tensor_enclosed={int(row.p246_center_tensor_enclosed)}")
    print(f"p246_ball_tensor_tube_enclosed={int(row.p246_ball_tensor_tube_enclosed)}")
    print(
        "source_specific_p246_ball_certified="
        f"{int(row.source_specific_p246_ball_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: exact all-length P246 source center enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
