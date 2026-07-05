"""Check the explicit low-order density/fraction coexistence residual."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    evaluate_chapter5_low_order_density_fraction_residual,
    solve_chapter5_low_order_coexistence_root,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factor = 1.2
    aggregate_density = 2.0
    nematic_fractions = (0.25, 0.5, 0.75)
    pressure_quadratic_coefficient = 0.25
    initial_p2 = 0.04

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho = factor * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=(d_rho,),
        lmax=lmax,
        initial_field=first_branch.isotropic_field + initial_p2 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=continuation,
        azimuth_points=128,
    )
    midpoint_total_density = aggregate_density * 0.5 * (
        comparison.entries[0].isotropic.mean_length
        + comparison.entries[0].nematic.mean_length
    )
    root = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=midpoint_total_density,
        nematic_fraction=0.5,
    )

    print("chapter5_low_order_density_fraction_residual")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_linear_shift={root.nematic_linear_shift:.12g}")
    print()
    print(
        "label\tnematic_fraction\ttotal_molecule_density\tpressure_residual\t"
        "global_molecule_residual\tconstant_residual\tlinear_residual\tmax_abs_residual"
    )
    first_total_density = None
    for fraction in nematic_fractions:
        total_density = aggregate_density * (
            (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
            + fraction * comparison.entries[0].nematic.mean_length
        )
        if first_total_density is None:
            first_total_density = total_density
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=comparison.entries[0].isotropic,
            nematic=comparison.entries[0].nematic,
            isotropic_aggregate_density=aggregate_density,
            nematic_aggregate_density=aggregate_density,
            nematic_fraction=fraction,
            total_molecule_density=total_density,
            nematic_linear_shift=root.nematic_linear_shift,
        )
        print(
            f"on_family\t"
            f"{residual.nematic_fraction:.12g}\t"
            f"{residual.total_molecule_density:.12g}\t"
            f"{residual.pressure_residual:.12g}\t"
            f"{residual.global_molecule_residual:.12g}\t"
            f"{residual.chemical_potential_constant_residual:.12g}\t"
            f"{residual.chemical_potential_linear_residual:.12g}\t"
            f"{residual.max_abs_residual:.12g}"
        )

    off_family = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=aggregate_density,
        nematic_aggregate_density=aggregate_density,
        nematic_fraction=nematic_fractions[-1],
        total_molecule_density=first_total_density,
        nematic_linear_shift=root.nematic_linear_shift,
    )
    print(
        f"off_family\t"
        f"{off_family.nematic_fraction:.12g}\t"
        f"{off_family.total_molecule_density:.12g}\t"
        f"{off_family.pressure_residual:.12g}\t"
        f"{off_family.global_molecule_residual:.12g}\t"
        f"{off_family.chemical_potential_constant_residual:.12g}\t"
        f"{off_family.chemical_potential_linear_residual:.12g}\t"
        f"{off_family.max_abs_residual:.12g}"
    )

    print()
    print(
        "pressure_hook\tisotropic_aggregate_density\tnematic_aggregate_density\t"
        "pressure_quadratic_coefficient\texcess_free_energy_quadratic_coefficient\t"
        "pressure_residual\tconstant_residual\tlinear_residual\tmax_abs_residual"
    )
    for label, pressure_coefficient, excess_coefficient in (
        ("ideal_split", 0.0, 0.0),
        ("pressure_only_split", pressure_quadratic_coefficient, 0.0),
        ("thermo_excess_split", 0.0, pressure_quadratic_coefficient),
    ):
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=comparison.entries[0].isotropic,
            nematic=comparison.entries[0].nematic,
            isotropic_aggregate_density=1.9,
            nematic_aggregate_density=2.1,
            nematic_fraction=0.5,
            total_molecule_density=midpoint_total_density,
            nematic_linear_shift=root.nematic_linear_shift,
            pressure_quadratic_coefficient=pressure_coefficient,
            excess_free_energy_quadratic_coefficient=excess_coefficient,
        )
        print(
            f"{label}\t"
            f"{residual.isotropic_aggregate_density:.12g}\t"
            f"{residual.nematic_aggregate_density:.12g}\t"
            f"{residual.pressure_quadratic_coefficient:.12g}\t"
            f"{residual.excess_free_energy_quadratic_coefficient:.12g}\t"
            f"{residual.pressure_residual:.12g}\t"
            f"{residual.chemical_potential_constant_residual:.12g}\t"
            f"{residual.chemical_potential_linear_residual:.12g}\t"
            f"{residual.max_abs_residual:.12g}"
        )


if __name__ == "__main__":
    main()
