"""Check the Chapter 6 effective excluded-cell entropy bridge."""

from chromonic.chapter6_entropy import (
    chapter6_effective_excluded_cell_entropy_bridge,
    chapter6_effective_excluded_cell_mixture_thermodynamic_state,
    chapter6_effective_excluded_cell_pair_matrix_phase_residual,
    chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state,
    chapter6_effective_excluded_cell_thermodynamic_bridge,
)
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf
import numpy as np


def _print_bridge(name: str, bridge) -> None:
    print(name)
    print(f"parallel_lattice_excluded_cells={bridge.parallel_lattice_excluded_cells:.12g}")
    print(
        "angular_excluded_cell_contribution="
        f"{bridge.angular_excluded_cell_contribution:.12g}"
    )
    print(f"effective_excluded_cells={bridge.effective_excluded_cells:.12g}")
    print(
        "aligned_entropy_over_kb="
        f"{bridge.aligned_chapter6_mixing_entropy_over_kb:.12g}"
    )
    print(
        "arbitrary_orientation_entropy_over_kb="
        f"{bridge.arbitrary_orientation_mixing_entropy_over_kb:.12g}"
    )


def _print_thermodynamic(name: str, state) -> None:
    print(f"{name}_thermodynamic")
    print(f"free_energy_over_kbt={state.free_energy_over_kbt:.12g}")
    print(
        "cylinder_chemical_potential_over_kbt="
        f"{state.cylinder_chemical_potential_over_kbt:.12g}"
    )
    print(
        "osmotic_pressure_proxy_over_kbt="
        f"{state.osmotic_pressure_proxy_over_kbt:.12g}"
    )


def main() -> None:
    grid = axisymmetric_grid(num_points=96)
    length = 3.0
    diameter = 0.2
    common = dict(
        cylinder_count=2.0,
        solvent_cell_count=100.0,
        cylinder_length=length,
        cylinder_diameter=diameter,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    isotropic = chapter6_effective_excluded_cell_entropy_bridge(
        grid,
        uniform_odf(grid),
        **common,
    )
    aligned = chapter6_effective_excluded_cell_entropy_bridge(
        grid,
        boltzmann_odf(grid, -960.0 * legendre_p2(grid.nodes)),
        **common,
    )
    isotropic_thermo = chapter6_effective_excluded_cell_thermodynamic_bridge(
        grid,
        uniform_odf(grid),
        **common,
    )
    aligned_distribution = boltzmann_odf(grid, -960.0 * legendre_p2(grid.nodes))
    aligned_thermo = chapter6_effective_excluded_cell_thermodynamic_bridge(
        grid,
        aligned_distribution,
        **common,
    )

    print("chapter6_effective_excluded_cell_bridge")
    _print_bridge("isotropic", isotropic)
    _print_thermodynamic("isotropic", isotropic_thermo)
    print()
    _print_bridge("strongly_aligned", aligned)
    _print_thermodynamic("strongly_aligned", aligned_thermo)
    print()
    print(
        "aligned_angular_to_isotropic_angular_ratio="
        f"{aligned.angular_excluded_cell_contribution / isotropic.angular_excluded_cell_contribution:.12g}"
    )
    print()
    mixture = chapter6_effective_excluded_cell_mixture_thermodynamic_state(
        grid,
        uniform_odf(grid),
        cylinder_counts=np.array([1.2, 0.7]),
        cylinder_lengths=np.array([2.0, 4.0]),
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    print("two_length_mixture")
    print(f"total_lattice_cells={mixture.total_lattice_cells:.12g}")
    print(f"total_excluded_cells={mixture.total_excluded_cells:.12g}")
    print(f"average_excluded_cells={mixture.average_excluded_cells:.12g}")
    print(f"free_energy_over_kbt={mixture.free_energy_over_kbt:.12g}")
    print(
        "cylinder_chemical_potentials_over_kbt="
        + ",".join(f"{value:.12g}" for value in mixture.cylinder_chemical_potentials_over_kbt)
    )
    print(f"osmotic_pressure_proxy_over_kbt={mixture.osmotic_pressure_proxy_over_kbt:.12g}")
    print()
    pair_distributions = np.vstack(
        [
            boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )
    pair = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        pair_distributions,
        cylinder_counts=np.array([1.2, 0.7]),
        cylinder_lengths=np.array([2.0, 4.0]),
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    print("two_length_pair_matrix")
    print("pair_excluded_cell_matrix")
    for row in pair.pair_excluded_cell_matrix:
        print(",".join(f"{value:.12g}" for value in row))
    print(f"total_pair_excluded_cells={pair.total_pair_excluded_cells:.12g}")
    print(f"average_excluded_cells={pair.average_excluded_cells:.12g}")
    print(f"free_energy_over_kbt={pair.free_energy_over_kbt:.12g}")
    print(
        "cylinder_chemical_potentials_over_kbt="
        + ",".join(f"{value:.12g}" for value in pair.cylinder_chemical_potentials_over_kbt)
    )
    print(f"osmotic_pressure_proxy_over_kbt={pair.osmotic_pressure_proxy_over_kbt:.12g}")
    print()
    isotropic_pair = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        np.vstack([uniform_odf(grid), uniform_odf(grid)]),
        cylinder_counts=np.array([1.4, 0.5]),
        cylinder_lengths=np.array([2.0, 4.0]),
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    phase_residual = chapter6_effective_excluded_cell_pair_matrix_phase_residual(
        isotropic_pair,
        pair,
    )
    print("pair_matrix_phase_residual")
    print(
        "chemical_potential_residuals="
        + ",".join(f"{value:.12g}" for value in phase_residual.chemical_potential_residuals)
    )
    print(
        "max_chemical_potential_residual="
        f"{phase_residual.max_chemical_potential_residual:.12g}"
    )
    print(f"pressure_residual={phase_residual.pressure_residual:.12g}")
    print(f"fractionation_ratio={phase_residual.fractionation_ratio:.12g}")


if __name__ == "__main__":
    main()
