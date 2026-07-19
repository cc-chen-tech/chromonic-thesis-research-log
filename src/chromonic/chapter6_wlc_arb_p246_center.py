"""Source-center P2/P4/P6 fixed-mass fourth-tensor enclosure."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    Chapter6ArbFixedMassDirectionJet,
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    CHAPTER6_P246_TENSOR_DIRECTIONS,
    Chapter6ArbSymmetricFourthTensor,
    evaluate_chapter6_arb_symmetric_fourth_tensor,
)


@dataclass(frozen=True)
class Chapter6ArbP246CenterTensor:
    """Complete fixed-mass fourth tensor at one P2/P4/P6 source point."""

    directional_jets: tuple[Chapter6ArbFixedMassDirectionJet, ...]
    tensor: Chapter6ArbSymmetricFourthTensor
    frobenius_norm_upper_bound: float
    working_energy_radius: float
    center_tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    remaining_outward_allowance: float
    infinite_geometric_split_length: int
    every_directional_jet_enclosed: bool
    p246_center_tensor_enclosed: bool
    p246_center_budget_positive: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p246_ball_tensor_tube_enclosed: bool
    source_specific_p246_ball_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.every_directional_jet_enclosed
            and self.tensor.closed
            and self.p246_center_tensor_enclosed
            and self.p246_center_budget_positive
            and self.infinite_length_sum_certified == self.length_cutoff_removed
            and not self.p246_ball_tensor_tube_enclosed
            and not self.source_specific_p246_ball_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p246_center_tensor_enclosed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def evaluate_chapter6_arb_p246_center_tensor(
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    lambda_effective: float,
    activity_prefactor: float,
    target_molecular_density: float,
    spectral_gap_lower: float,
    working_energy_radius: float,
    outward_tensor_variation_allowance: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
) -> Chapter6ArbP246CenterTensor:
    """Enclose all 15 fourth-response components at the source center."""

    radius = _positive_real(working_energy_radius, "working_energy_radius")
    allowance = _positive_real(
        outward_tensor_variation_allowance,
        "outward_tensor_variation_allowance",
    )
    gaunts = tuple(gaunt_matrices)
    weights = tuple(interaction_weights)
    if len(gaunts) != 3 or len(weights) != 3:
        raise ValueError("P246 center evaluation requires exactly three modes")
    if not isinstance(exact_infinite_length, bool):
        raise TypeError("exact_infinite_length must be a boolean")
    if (
        isinstance(infinite_geometric_split_length, bool)
        or not isinstance(infinite_geometric_split_length, int)
        or infinite_geometric_split_length < 0
    ):
        raise ValueError(
            "infinite_geometric_split_length must be a nonnegative integer"
        )

    jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=generator,
            gaunt_matrices=gaunts,
            interaction_weights=weights,
            direction_coordinates=direction,
            lambda_effective=lambda_effective,
            activity_prefactor=activity_prefactor,
            target_molecular_density=target_molecular_density,
            spectral_gap_lower=spectral_gap_lower,
            length_cutoff=length_cutoff,
            precision_bits=precision_bits,
            normalize_direction_coordinates=True,
            exact_infinite_length=exact_infinite_length,
            infinite_geometric_split_length=infinite_geometric_split_length,
        )
        for direction in CHAPTER6_P246_TENSOR_DIRECTIONS
    )
    every_jet_enclosed = bool(len(jets) == 15 and all(jet.closed for jet in jets))
    if not every_jet_enclosed:
        raise RuntimeError("at least one P246 center directional jet did not close")

    tensor = evaluate_chapter6_arb_symmetric_fourth_tensor(
        tuple(jet.normalized_fourth_derivative_ball for jet in jets)
    )
    frobenius_upper = tensor.frobenius_norm_upper_bound
    charge = math.nextafter(frobenius_upper * radius, math.inf)
    remaining = math.nextafter(allowance - charge, -math.inf)
    center_enclosed = bool(tensor.closed and math.isfinite(charge))
    budget_positive = bool(center_enclosed and remaining > 0.0)

    return Chapter6ArbP246CenterTensor(
        directional_jets=jets,
        tensor=tensor,
        frobenius_norm_upper_bound=frobenius_upper,
        working_energy_radius=radius,
        center_tensor_variation_charge=charge,
        outward_tensor_variation_allowance=allowance,
        remaining_outward_allowance=remaining,
        infinite_geometric_split_length=infinite_geometric_split_length,
        every_directional_jet_enclosed=every_jet_enclosed,
        p246_center_tensor_enclosed=center_enclosed,
        p246_center_budget_positive=budget_positive,
        infinite_length_sum_certified=exact_infinite_length,
        length_cutoff_removed=exact_infinite_length,
        p246_ball_tensor_tube_enclosed=False,
        source_specific_p246_ball_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p246_center_tensor_enclosed"
            if budget_positive
            else "chapter6_arb_p246_center_tensor_not_enclosed"
        ),
    )
