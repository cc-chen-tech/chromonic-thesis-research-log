"""Check the Chapter 6 arbitrary-orientation effective entropy functional."""

from chromonic.chapter6_entropy import (
    diagnose_chapter6_arbitrary_orientation_effective_entropy_functional,
)
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf


def _print_state(name: str, state) -> None:
    print(f"[{name}]")
    print(f"effective_excluded_cells={state.effective_excluded_cells:.12g}")
    print(
        "parallel_lattice_excluded_cells="
        f"{state.parallel_lattice_excluded_cells:.12g}"
    )
    print(
        "angular_excluded_cell_contribution="
        f"{state.angular_excluded_cell_contribution:.12g}"
    )
    print(
        "positional_mixing_entropy_over_kb="
        f"{state.positional_mixing_entropy_over_kb:.12g}"
    )
    print(
        "orientational_free_energy_over_kbt="
        f"{state.orientational_free_energy_over_kbt:.12g}"
    )
    print(f"total_entropy_over_kb={state.total_entropy_over_kb:.12g}")
    print(f"total_free_energy_over_kbt={state.total_free_energy_over_kbt:.12g}")
    print(
        "aligned_positional_entropy_error="
        f"{state.aligned_positional_entropy_error:.12g}"
    )


def main() -> None:
    grid = axisymmetric_grid(num_points=96)
    p2 = legendre_p2(grid.nodes)
    common = dict(
        cylinder_count=2.0,
        solvent_cell_count=100.0,
        cylinder_length=3.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    states = {
        "isotropic": diagnose_chapter6_arbitrary_orientation_effective_entropy_functional(
            grid,
            uniform_odf(grid),
            **common,
        ),
        "nematic_kappa_8": diagnose_chapter6_arbitrary_orientation_effective_entropy_functional(
            grid,
            boltzmann_odf(grid, -8.0 * p2),
            **common,
        ),
        "aligned_kappa_960": diagnose_chapter6_arbitrary_orientation_effective_entropy_functional(
            grid,
            boltzmann_odf(grid, -960.0 * p2),
            **common,
        ),
    }

    print("chapter6_arbitrary_orientation_effective_entropy_functional")
    print(f"closure_kind={states['isotropic'].closure_kind}")
    print(f"entropy_formula={states['isotropic'].entropy_formula}")
    print(f"free_energy_formula={states['isotropic'].free_energy_formula}")
    print(f"limit_statement={states['isotropic'].limit_statement}")
    for name, state in states.items():
        _print_state(name, state)


if __name__ == "__main__":
    main()
