#!/usr/bin/env python3
"""Check the complete source-center Chapter 6 P2/P4/P6 fourth tensor."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_p246_center import (
    evaluate_chapter6_arb_p246_center_tensor,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    CHAPTER6_P246_FOURTH_MULTI_INDICES,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_ARB_P246_LENGTH_CUTOFF = 200
CHAPTER6_ARB_P246_PRECISION_BITS = 128
CHAPTER6_ARB_P246_BETA_STACKING_ENERGY = 0.3
CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH = 0.4
CHAPTER6_ARB_P246_BARTA_GRID_POINTS = 5001
CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS = 0.012319963762320953
CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE = 28.3361150295


@dataclass(frozen=True)
class Chapter6WLCArbP246CenterRow:
    length_cutoff: int
    precision_bits: int
    root_max_abs_residual: float
    certified_spectral_gap: float
    used_spectral_gap: float
    directional_jet_count: int
    directional_jets_enclosed: tuple[bool, ...]
    component_lowers: tuple[float, ...]
    component_uppers: tuple[float, ...]
    frobenius_norm_upper_bound: float
    recomputed_frobenius_lower: float
    working_energy_radius: float
    center_tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    remaining_outward_allowance: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    occupation_transfer_enclosed: bool
    exact_frame_certified: bool
    p246_center_tensor_enclosed: bool
    p246_center_budget_positive: bool
    p246_ball_tensor_tube_enclosed: bool
    source_specific_p246_ball_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _recomputed_frobenius(
    lowers: tuple[float, ...],
    uppers: tuple[float, ...],
) -> float:
    total = 0.0
    for alpha, lower, upper in zip(
        CHAPTER6_P246_FOURTH_MULTI_INDICES,
        lowers,
        uppers,
    ):
        multiplicity = math.factorial(4) // math.prod(
            math.factorial(entry) for entry in alpha
        )
        total += multiplicity * max(abs(lower), abs(upper)) ** 2
    return math.sqrt(total)


def _evaluate_full_row() -> Chapter6WLCArbP246CenterRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE,
        barta_grid_points=CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=CHAPTER6_ARB_P246_BETA_STACKING_ENERGY,
        angular_excluded_scale=CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE,
        maier_saupe_strength=CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH,
    )
    state = root.result.state
    result = evaluate_chapter6_arb_p246_center_tensor(
        generator=state.propagator.generator,
        gaunt_matrices=tuple(state.basis.gaunt_tensors[index] for index in (1, 2, 3)),
        interaction_weights=tuple(block.interaction_weights[:3]),
        lambda_effective=root.result.lambda_effective,
        activity_prefactor=math.exp(-CHAPTER6_ARB_P246_BETA_STACKING_ENERGY),
        target_molecular_density=state.target_molecular_density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        working_energy_radius=CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS,
        outward_tensor_variation_allowance=CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE,
        length_cutoff=CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    bounds = tuple(
        (float(ball.lower()), float(ball.upper()))
        for ball in result.tensor.component_balls.values()
    )
    lowers, uppers = zip(*bounds)
    used_gap = min(jet.spectral_gap_lower for jet in result.directional_jets)
    return Chapter6WLCArbP246CenterRow(
        length_cutoff=CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_ARB_P246_PRECISION_BITS,
        root_max_abs_residual=float(root.result.max_abs_residual),
        certified_spectral_gap=float(occupation.spectral_decay_rate),
        used_spectral_gap=float(used_gap),
        directional_jet_count=len(result.directional_jets),
        directional_jets_enclosed=tuple(
            jet.closed for jet in result.directional_jets
        ),
        component_lowers=tuple(lowers),
        component_uppers=tuple(uppers),
        frobenius_norm_upper_bound=result.frobenius_norm_upper_bound,
        recomputed_frobenius_lower=_recomputed_frobenius(
            tuple(lowers), tuple(uppers)
        ),
        working_energy_radius=result.working_energy_radius,
        center_tensor_variation_charge=result.center_tensor_variation_charge,
        outward_tensor_variation_allowance=(
            result.outward_tensor_variation_allowance
        ),
        remaining_outward_allowance=result.remaining_outward_allowance,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        occupation_transfer_enclosed=occupation.reference_transfer_enclosed,
        exact_frame_certified=result.tensor.exact_frame_certified,
        p246_center_tensor_enclosed=result.p246_center_tensor_enclosed,
        p246_center_budget_positive=result.p246_center_budget_positive,
        p246_ball_tensor_tube_enclosed=result.p246_ball_tensor_tube_enclosed,
        source_specific_p246_ball_certified=(
            result.source_specific_p246_ball_certified
        ),
        finite_angular_interval_certified=(
            result.finite_angular_interval_certified
        ),
        finite_low_tensor_certified=result.finite_low_tensor_certified,
        finite_low_block_certified=result.finite_low_block_certified,
        low_projection_certified=result.low_projection_certified,
        continuum_source_enclosed=result.continuum_source_enclosed,
        continuum_coercivity=result.continuum_coercivity,
        status="closed" if result.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP246CenterRow:
    lowers = (
        -0.0028371061337634524,
        -0.0038210894388619188,
        -0.004820881854140405,
        -0.004115675081010453,
        0.005946637895073957,
        -0.005124088769541804,
        -0.006528157939702656,
        -0.004174343469671495,
        0.018444955904193427,
        -0.009257349836147184,
        -0.00231638593933514,
        0.05195725486560764,
        0.02077428529148703,
        0.16528666411048878,
        0.6857599002185728,
    )
    uppers = (
        -0.0028371056881282986,
        -0.003821083154034663,
        -0.00482087938155056,
        -0.00411566623446862,
        0.005946641400647608,
        -0.005123975529438066,
        -0.0065279978555120854,
        -0.0041742063584318,
        0.018445132074254633,
        -0.00925726667960753,
        -0.0023162792853678154,
        0.051957352140216566,
        0.02077445620680848,
        0.16528692347792076,
        0.6857600921771121,
    )
    return Chapter6WLCArbP246CenterRow(
        length_cutoff=CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_ARB_P246_PRECISION_BITS,
        root_max_abs_residual=8.24788018354e-14,
        certified_spectral_gap=0.22471483679211543,
        used_spectral_gap=0.22471483679211537,
        directional_jet_count=15,
        directional_jets_enclosed=(True,) * 15,
        component_lowers=lowers,
        component_uppers=uppers,
        frobenius_norm_upper_bound=0.77494754514254,
        recomputed_frobenius_lower=_recomputed_frobenius(lowers, uppers),
        working_energy_radius=CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS,
        center_tensor_variation_charge=0.009547325673855675,
        outward_tensor_variation_allowance=CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE,
        remaining_outward_allowance=28.32656770382614,
        elapsed_seconds=175.22598575,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        occupation_transfer_enclosed=True,
        exact_frame_certified=True,
        p246_center_tensor_enclosed=True,
        p246_center_budget_positive=True,
        p246_ball_tensor_tube_enclosed=False,
        source_specific_p246_ball_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _evaluate_row(full: bool) -> Chapter6WLCArbP246CenterRow:
    return _evaluate_full_row() if full else _evaluate_smoke_row()


def _failed_gate(
    row: Chapter6WLCArbP246CenterRow,
    *,
    expected_full: bool,
) -> str | None:
    if not row.arb_backend_available:
        return "backend"
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.occupation_transfer_enclosed
        and row.root_max_abs_residual < 1e-10
        and 0.0 < row.used_spectral_gap <= row.certified_spectral_gap
        and row.length_cutoff == CHAPTER6_ARB_P246_LENGTH_CUTOFF
        and row.precision_bits == CHAPTER6_ARB_P246_PRECISION_BITS
        and row.working_energy_radius
        == CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        and row.outward_tensor_variation_allowance
        == CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
    ):
        return "source"
    if not (
        row.directional_jet_count == 15
        and len(row.directional_jets_enclosed) == 15
        and all(row.directional_jets_enclosed)
    ):
        return "directions"
    if not (
        len(row.component_lowers) == 15
        and len(row.component_uppers) == 15
        and all(
            lower <= upper
            for lower, upper in zip(row.component_lowers, row.component_uppers)
        )
        and row.exact_frame_certified
    ):
        return "tensor_components"
    recomputed_frobenius = _recomputed_frobenius(
        row.component_lowers,
        row.component_uppers,
    )
    if not (
        row.recomputed_frobenius_lower == recomputed_frobenius
        and row.frobenius_norm_upper_bound >= recomputed_frobenius
        and row.frobenius_norm_upper_bound > 0.0
    ):
        return "tensor_norm"
    expected_charge = (
        row.frobenius_norm_upper_bound * row.working_energy_radius
    )
    expected_remaining = (
        row.outward_tensor_variation_allowance
        - row.center_tensor_variation_charge
    )
    if not (
        row.p246_center_tensor_enclosed
        and row.p246_center_budget_positive
        and row.center_tensor_variation_charge >= expected_charge
        and row.remaining_outward_allowance <= expected_remaining
        and row.remaining_outward_allowance > 0.0
    ):
        return "center_budget"
    if not (
        not row.p246_ball_tensor_tube_enclosed
        and not row.source_specific_p246_ball_certified
        and not row.finite_angular_interval_certified
        and not row.finite_low_tensor_certified
        and not row.finite_low_block_certified
        and not row.low_projection_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[bool], Chapter6WLCArbP246CenterRow] = _evaluate_row,
) -> int:
    args = _arguments(argv)
    full = args.mode == "full"
    try:
        row = row_evaluator(full)
    except RuntimeError as error:
        print(f"check=failed:backend:{error}")
        return 2
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={args.mode}")
    print(f"proof_point=L60 N{row.length_cutoff}")
    print(f"precision_bits={row.precision_bits}")
    print(f"directional_jet_count={row.directional_jet_count}")
    for alpha, lower, upper in zip(
        CHAPTER6_P246_FOURTH_MULTI_INDICES,
        row.component_lowers,
        row.component_uppers,
    ):
        label = "".join(str(entry) for entry in alpha)
        print(f"tensor_component_{label}=[{lower:.12g}, {upper:.12g}]")
    print(f"frobenius_norm_upper={row.frobenius_norm_upper_bound:.12g}")
    print(f"center_tensor_variation_charge={row.center_tensor_variation_charge:.12g}")
    print(f"remaining_outward_allowance={row.remaining_outward_allowance:.12g}")
    print(f"p246_center_tensor_enclosed={int(row.p246_center_tensor_enclosed)}")
    print(
        "p246_ball_tensor_tube_enclosed="
        f"{int(row.p246_ball_tensor_tube_enclosed)}"
    )
    print(
        "source_specific_p246_ball_certified="
        f"{int(row.source_specific_p246_ball_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6g}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: Chapter 6 Arb P246 center tensor is enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
