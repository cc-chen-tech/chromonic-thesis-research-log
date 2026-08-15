"""Check the Chapter 6 arbitrary-orientation entropy closure ledger."""

import numpy as np

from chromonic.chapter6_entropy import (
    chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step,
    chapter6_effective_excluded_cell_pair_matrix_binodal_residual_vector,
    continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density,
    diagnose_chapter6_arbitrary_orientation_entropy_closure,
    iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_once,
    iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_split,
    solve_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_multimode_corrector,
    solve_chapter6_effective_excluded_cell_pair_matrix_barrier_multimode_corrector,
    solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector,
    solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector,
)
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf


def main() -> None:
    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    counts = np.array([1.2, 0.7])
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )
    ledger = diagnose_chapter6_arbitrary_orientation_entropy_closure(
        grid,
        distributions,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        damping=0.25,
        relaxation_steps=4,
        azimuth_points=160,
    )
    correction = chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step(
        grid,
        distributions,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        damping=1.0,
        azimuth_points=160,
    )
    coupled_grid = axisymmetric_grid(num_points=40)
    coupled_lengths = np.array([2.0, 4.0])
    cloud_distributions = np.vstack(
        [uniform_odf(coupled_grid), uniform_odf(coupled_grid)]
    )
    shadow_distributions = np.vstack(
        [
            boltzmann_odf(coupled_grid, -0.5 * legendre_p2(coupled_grid.nodes)),
            boltzmann_odf(coupled_grid, -3.0 * legendre_p2(coupled_grid.nodes)),
        ]
    )
    coupled = iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_once(
        coupled_grid,
        cloud_distributions=cloud_distributions,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=coupled_lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        shadow_distributions=shadow_distributions,
        odf_damping=1.0,
        root_tolerance=1e-9,
        root_max_iterations=12,
        azimuth_points=128,
    )
    split = iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_split(
        coupled_grid,
        cloud_distributions=cloud_distributions,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=coupled_lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        shadow_distributions=shadow_distributions,
        odf_damping=1.0,
        max_iterations=3,
        root_tolerance=1e-9,
        root_max_iterations=12,
        azimuth_points=128,
    )
    coupled_p2 = solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector(
        coupled_grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=coupled_lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        initial_cloud_p2_strengths=np.array([0.0, 0.0]),
        initial_shadow_p2_strengths=np.array([0.5, 3.0]),
        max_iterations=6,
        root_tolerance=1e-9,
        azimuth_points=128,
    )
    coupled_multimode = solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector(
        coupled_grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=coupled_lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        mode_degrees=np.array([2, 4, 6]),
        initial_cloud_mode_strengths=np.zeros((2, 3)),
        initial_shadow_mode_strengths=np.array(
            [
                [0.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ),
        max_iterations=6,
        root_tolerance=1e-9,
        azimuth_points=128,
    )
    coupled_barrier = solve_chapter6_effective_excluded_cell_pair_matrix_barrier_multimode_corrector(
        coupled_grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=coupled_lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        mode_degrees=np.array([2, 4, 6]),
        initial_cloud_mode_strengths=np.zeros((2, 3)),
        initial_shadow_mode_strengths=np.array(
            [
                [0.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ),
        max_iterations=10,
        root_tolerance=1e-9,
        azimuth_points=128,
        feasibility_margin_floor=0.05,
        barrier_weight=0.1,
    )
    coupled_anchored_barrier = (
        solve_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_multimode_corrector(
            coupled_grid,
            parent_number_fractions=np.array([0.75, 0.25]),
            initial_cloud_total_count=1.8,
            initial_shadow_counts=np.array([1.1, 0.65]),
            cylinder_lengths=coupled_lengths,
            solvent_cell_count=120.0,
            cylinder_diameter=0.15,
            solvent_cell_volume=1.0,
            mode_degrees=np.array([2, 4, 6]),
            initial_cloud_mode_strengths=np.zeros((2, 3)),
            initial_shadow_mode_strengths=np.array(
                [
                    [0.5, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                ]
            ),
            max_iterations=10,
            root_tolerance=1e-9,
            azimuth_points=128,
            feasibility_margin_floor=0.05,
            minimum_total_count_fraction=0.25,
            count_anchor_weight=0.05,
            barrier_weight=0.1,
        )
    )
    anchored_parent_branch = (
        continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density(
            coupled_grid,
            parent_number_fractions=np.array([0.75, 0.25]),
            base_cloud_total_count=1.8,
            base_shadow_counts=np.array([1.1, 0.65]),
            parent_density_scale_factors=np.array([1.0, 1.05]),
            cylinder_lengths=coupled_lengths,
            solvent_cell_count=120.0,
            cylinder_diameter=0.15,
            solvent_cell_volume=1.0,
            mode_degrees=np.array([2, 4, 6]),
            initial_cloud_mode_strengths=np.zeros((2, 3)),
            initial_shadow_mode_strengths=np.array(
                [
                    [0.5, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                ]
            ),
            max_iterations=10,
            root_tolerance=1e-9,
            azimuth_points=128,
            feasibility_margin_floor=0.05,
            minimum_total_count_fraction=0.25,
            count_anchor_weight=0.05,
            barrier_weight=0.1,
        )
    )
    binodal_residual = chapter6_effective_excluded_cell_pair_matrix_binodal_residual_vector(
        anchored_parent_branch.points[0],
        parent_number_fractions=np.array([0.75, 0.25]),
    )

    print("chapter6_arbitrary_orientation_entropy_closure")
    print(f"closure_kind={ledger.closure_kind}")
    print(
        "pair_excluded_cell_matrix="
        + ";".join(
            ",".join(f"{value:.12g}" for value in row)
            for row in ledger.pair_excluded_cell_matrix
        )
    )
    print(f"max_pair_matrix_asymmetry={ledger.max_pair_matrix_asymmetry:.12g}")
    print(f"initial_free_energy_over_kbt={ledger.initial_free_energy_over_kbt:.12g}")
    print(f"relaxed_free_energy_over_kbt={ledger.relaxed_free_energy_over_kbt:.12g}")
    print(f"free_energy_reduction={ledger.free_energy_reduction:.12g}")
    print(
        "free_energy_history="
        + ",".join(f"{value:.12g}" for value in ledger.relaxation.free_energy_history)
    )
    print(
        "stationarity_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in ledger.relaxation.stationarity_residual_history
        )
    )
    print(
        "step_residual_history="
        + ",".join(f"{value:.12g}" for value in ledger.relaxation.step_residual_history)
    )
    print(f"initial_max_stationarity_residual={ledger.initial_max_stationarity_residual:.12g}")
    print(f"relaxed_max_stationarity_residual={ledger.relaxed_max_stationarity_residual:.12g}")
    print(f"relaxation_iterations={ledger.relaxation.iterations}")
    print(f"relaxation_converged={int(ledger.relaxation.converged)}")
    print(f"next_problem={ledger.next_problem}")
    print("chapter6_pair_matrix_stationarity_correction")
    print(f"step_kind={correction.step_kind}")
    print(f"accepted={int(correction.accepted)}")
    print(f"requested_damping={correction.requested_damping:.12g}")
    print(f"accepted_damping={correction.accepted_damping:.12g}")
    print(
        "initial_max_stationarity_residual="
        f"{correction.initial_max_stationarity_residual:.12g}"
    )
    print(
        "corrected_max_stationarity_residual="
        f"{correction.corrected_max_stationarity_residual:.12g}"
    )
    print(
        "stationarity_residual_reduction="
        f"{correction.stationarity_residual_reduction:.12g}"
    )
    print(f"initial_free_energy_over_kbt={correction.initial_free_energy_over_kbt:.12g}")
    print(f"corrected_free_energy_over_kbt={correction.corrected_free_energy_over_kbt:.12g}")
    print(f"free_energy_cost={correction.free_energy_cost:.12g}")
    print(f"next_problem={correction.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_stationarity_corrected_step")
    print(f"step_kind={coupled.step_kind}")
    print(f"root_max_abs_residual={coupled.root.max_abs_residual:.12g}")
    print(f"initial_max_phase_residual={coupled.initial.max_phase_residual:.12g}")
    print(f"root_coupled_max_phase_residual={coupled.root_coupled.max_phase_residual:.12g}")
    print(f"corrected_max_phase_residual={coupled.corrected.max_phase_residual:.12g}")
    print(
        "root_cloud_stationarity="
        f"{coupled.root_coupled.max_cloud_stationarity_residual:.12g}"
    )
    print(
        "corrected_cloud_stationarity="
        f"{coupled.corrected.max_cloud_stationarity_residual:.12g}"
    )
    print(
        "root_shadow_stationarity="
        f"{coupled.root_coupled.max_shadow_stationarity_residual:.12g}"
    )
    print(
        "corrected_shadow_stationarity="
        f"{coupled.corrected.max_shadow_stationarity_residual:.12g}"
    )
    print(f"cloud_correction_accepted={int(coupled.cloud_correction.accepted)}")
    print(f"shadow_correction_accepted={int(coupled.shadow_correction.accepted)}")
    print(f"cloud_free_energy_cost={coupled.cloud_correction.free_energy_cost:.12g}")
    print(f"shadow_free_energy_cost={coupled.shadow_correction.free_energy_cost:.12g}")
    print(f"corrected_max_abs_residual={coupled.corrected.max_abs_residual:.12g}")
    print(f"next_problem={coupled.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_stationarity_corrected_split_iteration")
    print(f"iteration_kind={split.iteration_kind}")
    print(f"iterations={split.iterations}")
    print(f"converged={int(split.converged)}")
    print(f"termination_reason={split.termination_reason}")
    print(f"initial_max_abs_residual={split.initial_max_abs_residual:.12g}")
    print(f"final_max_abs_residual={split.final_max_abs_residual:.12g}")
    print(
        "corrected_max_abs_residual_history="
        + ",".join(
            f"{value:.12g}" for value in split.corrected_max_abs_residual_history
        )
    )
    print(
        "corrected_phase_residual_history="
        + ",".join(
            f"{value:.12g}" for value in split.corrected_phase_residual_history
        )
    )
    print(
        "corrected_cloud_stationarity_history="
        + ",".join(
            f"{value:.12g}" for value in split.corrected_cloud_stationarity_history
        )
    )
    print(
        "corrected_shadow_stationarity_history="
        + ",".join(
            f"{value:.12g}" for value in split.corrected_shadow_stationarity_history
        )
    )
    print(f"next_problem={split.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_p2_coupled_corrector")
    print(f"solver_kind={coupled_p2.solver_kind}")
    print(f"iterations={coupled_p2.iterations}")
    print(f"converged={int(coupled_p2.converged)}")
    print(f"initial_max_abs_residual={coupled_p2.initial_max_abs_residual:.12g}")
    print(f"final_max_abs_residual={coupled_p2.final_max_abs_residual:.12g}")
    print(f"initial_max_phase_residual={coupled_p2.initial_max_phase_residual:.12g}")
    print(f"final_max_phase_residual={coupled_p2.final_max_phase_residual:.12g}")
    print(
        "initial_max_shadow_stationarity_residual="
        f"{coupled_p2.initial_max_shadow_stationarity_residual:.12g}"
    )
    print(
        "final_max_shadow_stationarity_residual="
        f"{coupled_p2.final_max_shadow_stationarity_residual:.12g}"
    )
    print(
        "scaled_residual_history="
        + ",".join(f"{value:.12g}" for value in coupled_p2.scaled_residual_history)
    )
    print(
        "raw_residual_history="
        + ",".join(f"{value:.12g}" for value in coupled_p2.raw_residual_history)
    )
    print(
        "corrected_cloud_counts="
        + ",".join(f"{value:.12g}" for value in coupled_p2.corrected_cloud_counts)
    )
    print(
        "corrected_shadow_counts="
        + ",".join(f"{value:.12g}" for value in coupled_p2.corrected_shadow_counts)
    )
    print(
        "corrected_cloud_p2_strengths="
        + ",".join(f"{value:.12g}" for value in coupled_p2.corrected_cloud_p2_strengths)
    )
    print(
        "corrected_shadow_p2_strengths="
        + ",".join(f"{value:.12g}" for value in coupled_p2.corrected_shadow_p2_strengths)
    )
    print(f"next_problem={coupled_p2.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_multimode_coupled_corrector")
    print(f"solver_kind={coupled_multimode.solver_kind}")
    print(
        "mode_degrees="
        + ",".join(f"{value:d}" for value in coupled_multimode.mode_degrees)
    )
    print(f"iterations={coupled_multimode.iterations}")
    print(f"converged={int(coupled_multimode.converged)}")
    print(f"initial_max_abs_residual={coupled_multimode.initial_max_abs_residual:.12g}")
    print(f"final_max_abs_residual={coupled_multimode.final_max_abs_residual:.12g}")
    print(f"initial_max_phase_residual={coupled_multimode.initial_max_phase_residual:.12g}")
    print(f"final_max_phase_residual={coupled_multimode.final_max_phase_residual:.12g}")
    print(
        "initial_max_shadow_stationarity_residual="
        f"{coupled_multimode.initial_max_shadow_stationarity_residual:.12g}"
    )
    print(
        "final_max_shadow_stationarity_residual="
        f"{coupled_multimode.final_max_shadow_stationarity_residual:.12g}"
    )
    print(
        "scaled_residual_history="
        + ",".join(
            f"{value:.12g}" for value in coupled_multimode.scaled_residual_history
        )
    )
    print(
        "raw_residual_history="
        + ",".join(f"{value:.12g}" for value in coupled_multimode.raw_residual_history)
    )
    print(
        "corrected_cloud_counts="
        + ",".join(f"{value:.12g}" for value in coupled_multimode.corrected_cloud_counts)
    )
    print(
        "corrected_shadow_counts="
        + ",".join(f"{value:.12g}" for value in coupled_multimode.corrected_shadow_counts)
    )
    print(
        "corrected_cloud_mode_strengths="
        + ";".join(
            ",".join(f"{value:.12g}" for value in row)
            for row in coupled_multimode.corrected_cloud_mode_strengths
        )
    )
    print(
        "corrected_shadow_mode_strengths="
        + ";".join(
            ",".join(f"{value:.12g}" for value in row)
            for row in coupled_multimode.corrected_shadow_mode_strengths
        )
    )
    print(f"next_problem={coupled_multimode.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_barrier_multimode_corrector")
    print(f"solver_kind={coupled_barrier.solver_kind}")
    print(
        "mode_degrees="
        + ",".join(f"{value:d}" for value in coupled_barrier.mode_degrees)
    )
    print(f"iterations={coupled_barrier.iterations}")
    print(f"converged={int(coupled_barrier.converged)}")
    print(f"initial_max_abs_residual={coupled_barrier.initial_max_abs_residual:.12g}")
    print(f"final_max_abs_residual={coupled_barrier.final_max_abs_residual:.12g}")
    print(f"initial_max_phase_residual={coupled_barrier.initial_max_phase_residual:.12g}")
    print(f"final_max_phase_residual={coupled_barrier.final_max_phase_residual:.12g}")
    print(
        "initial_max_shadow_stationarity_residual="
        f"{coupled_barrier.initial_max_shadow_stationarity_residual:.12g}"
    )
    print(
        "final_max_shadow_stationarity_residual="
        f"{coupled_barrier.final_max_shadow_stationarity_residual:.12g}"
    )
    print(
        "scaled_residual_history="
        + ",".join(f"{value:.12g}" for value in coupled_barrier.scaled_residual_history)
    )
    print(
        "raw_residual_history="
        + ",".join(f"{value:.12g}" for value in coupled_barrier.raw_residual_history)
    )
    print(
        "barrier_objective_history="
        + ",".join(
            f"{value:.12g}" for value in coupled_barrier.barrier_objective_history
        )
    )
    print(
        "remaining_cell_fraction_history="
        + ",".join(
            f"{value:.12g}" for value in coupled_barrier.remaining_cell_fraction_history
        )
    )
    print(
        "min_remaining_cell_fraction="
        f"{coupled_barrier.min_remaining_cell_fraction:.12g}"
    )
    print(f"feasibility_margin_floor={coupled_barrier.feasibility_margin_floor:.12g}")
    print(f"barrier_weight={coupled_barrier.barrier_weight:.12g}")
    print(
        "corrected_cloud_counts="
        + ",".join(f"{value:.12g}" for value in coupled_barrier.corrected_cloud_counts)
    )
    print(
        "corrected_shadow_counts="
        + ",".join(f"{value:.12g}" for value in coupled_barrier.corrected_shadow_counts)
    )
    print(
        "corrected_cloud_mode_strengths="
        + ";".join(
            ",".join(f"{value:.12g}" for value in row)
            for row in coupled_barrier.corrected_cloud_mode_strengths
        )
    )
    print(
        "corrected_shadow_mode_strengths="
        + ";".join(
            ",".join(f"{value:.12g}" for value in row)
            for row in coupled_barrier.corrected_shadow_mode_strengths
        )
    )
    print(f"next_problem={coupled_barrier.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_anchored_barrier_multimode_corrector")
    print(f"solver_kind={coupled_anchored_barrier.solver_kind}")
    print(
        "mode_degrees="
        + ",".join(f"{value:d}" for value in coupled_anchored_barrier.mode_degrees)
    )
    print(f"iterations={coupled_anchored_barrier.iterations}")
    print(f"converged={int(coupled_anchored_barrier.converged)}")
    print(
        "initial_max_abs_residual="
        f"{coupled_anchored_barrier.initial_max_abs_residual:.12g}"
    )
    print(
        "final_max_abs_residual="
        f"{coupled_anchored_barrier.final_max_abs_residual:.12g}"
    )
    print(
        "initial_cloud_total_count="
        f"{coupled_anchored_barrier.initial_cloud_total_count:.12g}"
    )
    print(
        "final_cloud_total_count="
        f"{coupled_anchored_barrier.final_cloud_total_count:.12g}"
    )
    print(
        "initial_shadow_total_count="
        f"{coupled_anchored_barrier.initial_shadow_total_count:.12g}"
    )
    print(
        "final_shadow_total_count="
        f"{coupled_anchored_barrier.final_shadow_total_count:.12g}"
    )
    print(
        "total_count_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in coupled_anchored_barrier.total_count_fraction_history
        )
    )
    print(
        "min_total_count_fraction="
        f"{coupled_anchored_barrier.min_total_count_fraction:.12g}"
    )
    print(
        "minimum_total_count_fraction="
        f"{coupled_anchored_barrier.minimum_total_count_fraction:.12g}"
    )
    print(
        "remaining_cell_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in coupled_anchored_barrier.remaining_cell_fraction_history
        )
    )
    print(
        "min_remaining_cell_fraction="
        f"{coupled_anchored_barrier.min_remaining_cell_fraction:.12g}"
    )
    print(
        "feasibility_margin_floor="
        f"{coupled_anchored_barrier.feasibility_margin_floor:.12g}"
    )
    print(
        "count_anchor_weight="
        f"{coupled_anchored_barrier.count_anchor_weight:.12g}"
    )
    print(
        "scaled_residual_history="
        + ",".join(
            f"{value:.12g}" for value in coupled_anchored_barrier.scaled_residual_history
        )
    )
    print(
        "raw_residual_history="
        + ",".join(
            f"{value:.12g}" for value in coupled_anchored_barrier.raw_residual_history
        )
    )
    print(
        "anchored_objective_history="
        + ",".join(
            f"{value:.12g}"
            for value in coupled_anchored_barrier.anchored_objective_history
        )
    )
    print(
        "corrected_cloud_counts="
        + ",".join(
            f"{value:.12g}" for value in coupled_anchored_barrier.corrected_cloud_counts
        )
    )
    print(
        "corrected_shadow_counts="
        + ",".join(
            f"{value:.12g}" for value in coupled_anchored_barrier.corrected_shadow_counts
        )
    )
    print(
        "corrected_cloud_mode_strengths="
        + ";".join(
            ",".join(f"{value:.12g}" for value in row)
            for row in coupled_anchored_barrier.corrected_cloud_mode_strengths
        )
    )
    print(
        "corrected_shadow_mode_strengths="
        + ";".join(
            ",".join(f"{value:.12g}" for value in row)
            for row in coupled_anchored_barrier.corrected_shadow_mode_strengths
        )
    )
    print(f"next_problem={coupled_anchored_barrier.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_anchored_barrier_parent_density_continuation")
    print(f"solver_kind={anchored_parent_branch.solver_kind}")
    print(
        "parent_density_scale_factors="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.parent_density_scale_factors
        )
    )
    print(
        "initial_max_abs_residuals="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.initial_max_abs_residuals
        )
    )
    print(
        "final_max_abs_residuals="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.final_max_abs_residuals
        )
    )
    print(f"max_final_abs_residual={anchored_parent_branch.max_final_abs_residual:.12g}")
    print(
        "final_cloud_total_counts="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.final_cloud_total_counts
        )
    )
    print(
        "final_shadow_total_counts="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.final_shadow_total_counts
        )
    )
    print(
        "final_pressure_residuals="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.final_pressure_residuals
        )
    )
    print(
        "final_max_chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in anchored_parent_branch.final_max_chemical_potential_residuals
        )
    )
    print(
        "final_cloud_stationarity_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in anchored_parent_branch.final_cloud_stationarity_residuals
        )
    )
    print(
        "final_shadow_stationarity_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in anchored_parent_branch.final_shadow_stationarity_residuals
        )
    )
    print(
        "isotropic_mean_lengths="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.isotropic_mean_lengths
        )
    )
    print(
        "nematic_mean_lengths="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.nematic_mean_lengths
        )
    )
    print(
        "fractionation_ratios="
        + ",".join(
            f"{value:.12g}" for value in anchored_parent_branch.fractionation_ratios
        )
    )
    print(
        "parent_phase_fraction_candidates="
        + ",".join(
            f"{value:.12g}"
            for value in anchored_parent_branch.parent_phase_fraction_candidates
        )
    )
    print(
        "parent_fraction_reconstruction_max_errors="
        + ",".join(
            f"{value:.12g}"
            for value in anchored_parent_branch.parent_fraction_reconstruction_max_errors
        )
    )
    print(
        "phase_fraction_identifiability="
        + ",".join(
            f"{value:.12g}"
            for value in anchored_parent_branch.phase_fraction_identifiability
        )
    )
    print(f"min_total_count_fraction={anchored_parent_branch.min_total_count_fraction:.12g}")
    print(
        "minimum_total_count_fraction="
        f"{anchored_parent_branch.minimum_total_count_fraction:.12g}"
    )
    print(
        "min_remaining_cell_fraction="
        f"{anchored_parent_branch.min_remaining_cell_fraction:.12g}"
    )
    print(f"feasibility_margin_floor={anchored_parent_branch.feasibility_margin_floor:.12g}")
    print(
        "point_iterations="
        + ",".join(f"{point.iterations:d}" for point in anchored_parent_branch.points)
    )
    print(
        "point_converged="
        + ",".join(f"{int(point.converged):d}" for point in anchored_parent_branch.points)
    )
    print(f"next_problem={anchored_parent_branch.next_problem}")
    print("chapter6_pair_matrix_cloud_shadow_binodal_residual_vector")
    print(f"solver_kind={binodal_residual.solver_kind}")
    print("block_labels=" + ",".join(binodal_residual.block_labels))
    print(f"residual_vector_size={binodal_residual.residual_vector.size:d}")
    print(
        "phase_residual_vector="
        + ",".join(f"{value:.12g}" for value in binodal_residual.phase_residual_vector)
    )
    print(
        "lever_rule_residuals="
        + ",".join(f"{value:.12g}" for value in binodal_residual.lever_rule_residuals)
    )
    print(
        "reconstructed_parent_fractions="
        + ",".join(
            f"{value:.12g}" for value in binodal_residual.reconstructed_parent_fractions
        )
    )
    print(f"phase_fraction_candidate={binodal_residual.phase_fraction_candidate:.12g}")
    print(
        "phase_fraction_identifiability="
        f"{binodal_residual.phase_fraction_identifiability:.12g}"
    )
    print(f"max_phase_residual={binodal_residual.max_phase_residual:.12g}")
    print(
        "max_cloud_stationarity_residual="
        f"{binodal_residual.max_cloud_stationarity_residual:.12g}"
    )
    print(
        "max_shadow_stationarity_residual="
        f"{binodal_residual.max_shadow_stationarity_residual:.12g}"
    )
    print(f"max_lever_rule_residual={binodal_residual.max_lever_rule_residual:.12g}")
    print(f"max_abs_residual={binodal_residual.max_abs_residual:.12g}")
    print(f"next_problem={binodal_residual.next_problem}")


if __name__ == "__main__":
    main()
