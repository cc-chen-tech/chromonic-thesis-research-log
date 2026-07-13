"""Full-sphere entropy theory for arbitrarily oriented rigid cylinders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chapter6AlignedCellVirialBridge:
    """Low-density expansion of the thesis aligned-cylinder cell entropy."""

    cylinder_count: float
    placement_cells: float
    excluded_cells: float
    occupied_fraction: float
    exact_free_energy_over_kbt: float
    ideal_free_energy_over_kbt: float
    second_virial_free_energy_over_kbt: float
    cubic_remainder: float
    predicted_cubic_remainder: float
    cubic_remainder_ratio: float


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def chapter6_aligned_cell_virial_bridge(
    cylinder_count: float,
    placement_cells: float,
    excluded_cells: float,
) -> Chapter6AlignedCellVirialBridge:
    """Return the exact Chapter 6 cell free energy and its virial limit."""

    count = _positive(cylinder_count, "cylinder_count")
    placements = _positive(placement_cells, "placement_cells")
    excluded = _positive(excluded_cells, "excluded_cells")
    occupied = count * excluded / placements
    if occupied >= 1.0:
        raise ValueError("remaining placement fraction must be positive")

    exact = count * np.log(count / placements) + (
        placements - count * excluded
    ) * np.log1p(-occupied) / excluded
    ideal = count * (np.log(count / placements) - 1.0)
    second_virial = ideal + count**2 * excluded / (2.0 * placements)
    predicted_cubic = count**3 * excluded**2 / (6.0 * placements**2)
    remainder = exact - second_virial
    return Chapter6AlignedCellVirialBridge(
        cylinder_count=count,
        placement_cells=placements,
        excluded_cells=excluded,
        occupied_fraction=float(occupied),
        exact_free_energy_over_kbt=float(exact),
        ideal_free_energy_over_kbt=float(ideal),
        second_virial_free_energy_over_kbt=float(second_virial),
        cubic_remainder=float(remainder),
        predicted_cubic_remainder=float(predicted_cubic),
        cubic_remainder_ratio=float(remainder / predicted_cubic),
    )
