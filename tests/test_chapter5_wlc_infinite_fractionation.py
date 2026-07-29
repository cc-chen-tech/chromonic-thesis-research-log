from dataclasses import replace

import numpy as np
import pytest

import chromonic.chapter5_wlc_infinite_fractionation as infinite_fractionation_module
from scripts import check_chapter5_wlc_infinite_rigid_limit as rigid_checker
from scripts import check_chapter5_wlc_population_remainder as remainder_checker

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter5_wlc_infinite_fractionation import (
    evaluate_chapter5_wlc_infinite_fractionation,
    evaluate_chapter5_wlc_infinite_fractionation_modal_error,
    evaluate_chapter5_wlc_infinite_rigid_fractionation_powers,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    continue_chapter5_wlc_infinite_rigid_refinement,
)


def test_rigid_checkers_share_the_authoritative_schedule_object():
    assert not hasattr(rigid_checker, "SCHEDULE")
    assert (
        rigid_checker.CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    )
    assert (
        remainder_checker.CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    )


@pytest.fixture(scope="module")
def infinite_coexistence_root():
    basis = even_legendre_wlc_basis(12, 96)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=2.5,
        initial_nematic_molecular_density=3.2,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004]
            + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=96,
        maier_saupe_strength=0.4,
    )
    assert finite.converged
    seed = finite.result.nematic.result
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=seed.state.field_coefficients,
        initial_lambda_effective=seed.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-10,
        coexistence_tolerance=2e-8,
        phase_max_iterations=80,
        coexistence_max_iterations=80,
        maier_saupe_strength=0.4,
    )
    assert root.converged
    return root


def test_infinite_fractionation_reconstructs_all_length_ratios_and_tails(
    infinite_coexistence_root,
):
    lengths = np.arange(1, 201, dtype=int)
    law = evaluate_chapter5_wlc_infinite_fractionation(
        infinite_coexistence_root,
        lengths,
    )
    result = infinite_coexistence_root.result
    isotropic = result.isotropic
    nematic = result.nematic.result.state

    assert np.array_equal(law.lengths, lengths)
    assert law.max_abs_partition_reconstruction_error < 2e-11
    assert law.max_abs_thermodynamic_reconstruction_error < 2e-11
    assert law.physical_multiplier_residual < 2e-8
    assert law.isotropic_mean_length == pytest.approx(isotropic.mean_length)
    assert law.nematic_mean_length == pytest.approx(nematic.mean_length)
    assert law.mean_length_ratio == pytest.approx(
        nematic.mean_length / isotropic.mean_length
    )
    assert law.tails_normalizable
    assert law.isotropic_tail_exponent < 0.0
    assert law.nematic_tail_exponent < 0.0
    assert law.relative_tail_exponent > 0.0
    assert law.dominant_projection_weight > 0.0
    assert law.spectral_crossover_length > 0.0
    assert law.last_depleted_length < law.first_enriched_length
    assert law.single_sampled_crossover
    terminal_slopes = np.diff(law.log_density_ratios[-8:])
    assert np.max(
        np.abs(terminal_slopes - law.relative_tail_exponent)
    ) < 2e-11


@pytest.mark.parametrize(
    ("lengths", "message"),
    [
        (np.array([0, 1]), "positive"),
        (np.array([1.0, 2.5]), "integers"),
        (np.array([1, 1, 2]), "strictly increasing"),
        (np.array([1, 3, 4]), "contiguous"),
        (np.array([2, 3, 4]), "start at one"),
        (np.array([[1, 2]]), "one-dimensional"),
    ],
)
def test_infinite_fractionation_rejects_invalid_lengths(
    infinite_coexistence_root,
    lengths,
    message,
):
    with pytest.raises((TypeError, ValueError), match=message):
        evaluate_chapter5_wlc_infinite_fractionation(
            infinite_coexistence_root,
            lengths,
        )


def test_infinite_fractionation_rejects_unclosed_or_nonphysical_root(
    infinite_coexistence_root,
):
    with pytest.raises(ValueError, match="converged"):
        evaluate_chapter5_wlc_infinite_fractionation(
            replace(infinite_coexistence_root, converged=False),
            np.arange(1, 5),
        )
    with pytest.raises(ValueError, match="isotropic-to-nematic"):
        evaluate_chapter5_wlc_infinite_fractionation(
            replace(infinite_coexistence_root, transition_direction="unclassified"),
            np.arange(1, 5),
        )


@pytest.fixture(scope="module")
def infinite_rigid_refinement():
    basis = even_legendre_wlc_basis(18, 192)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004]
            + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=192,
    )
    assert finite.converged
    nematic = finite.result.nematic.result
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=120,
        coexistence_max_iterations=120,
    )
    assert refinement.modal_cutoff_converged
    return refinement


def test_infinite_rigid_fractionation_approaches_sqrt_mean_ratio_law(
    infinite_rigid_refinement,
    monkeypatch,
):
    low = evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(
        infinite_rigid_refinement,
        left_persistence_length=30.0,
        right_persistence_length=100.0,
        lengths=np.arange(1, 201),
    )
    high = evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(
        infinite_rigid_refinement,
        left_persistence_length=100.0,
        right_persistence_length=300.0,
        lengths=np.arange(1, 201),
    )

    assert high.mean_length_ratio_power == pytest.approx(0.507, abs=3e-3)
    assert high.mean_length_ratio_power_error < low.mean_length_ratio_power_error
    assert high.exponent_bound_satisfied
    assert high.right_relative_tail_error < high.left_relative_tail_error
    assert high.right_law.relative_tail_exponent > high.left_law.relative_tail_exponent
    assert high.right_law.first_enriched_length >= high.left_law.first_enriched_length
    assert high.right_sampled_crossover_to_mean < high.left_sampled_crossover_to_mean
    assert high.right_spectral_crossover_to_mean < high.left_spectral_crossover_to_mean
    assert high.left_fractionation_modal_error < 5e-4
    assert high.right_fractionation_modal_error < 5e-4
    assert high.fractionation_modal_converged
    assert not high.prefactors_converged
    assert high.status == "wlc_infinite_fractionation_exponent_converged"

    final_laws = []
    for persistence, degrees in infinite_rigid_refinement.schedule:
        point = next(
            candidate
            for candidate in infinite_rigid_refinement.points
            if candidate.persistence_length == persistence
            and candidate.maximum_degree == degrees[-1]
        )
        final_laws.append(
            evaluate_chapter5_wlc_infinite_fractionation(
                point.root,
                np.arange(1, 201),
            )
        )
    sampled_crossovers = np.array(
        [law.first_enriched_length for law in final_laws],
        dtype=float,
    )
    crossover_to_means = np.array(
        [
            law.first_enriched_length / law.nematic_mean_length
            for law in final_laws
        ]
    )
    spectral_crossover_to_means = np.array(
        [
            law.spectral_crossover_length / law.nematic_mean_length
            for law in final_laws
        ]
    )
    assert np.all(np.diff(sampled_crossovers) >= 0.0)
    assert crossover_to_means[-1] < crossover_to_means[0]
    assert np.all(np.diff(spectral_crossover_to_means) < 0.0)
    assert all(law.relative_tail_exponent > 0.0 for law in final_laws)
    fractionation_modal_errors = np.array(
        [
            evaluate_chapter5_wlc_infinite_fractionation_modal_error(
                infinite_rigid_refinement,
                persistence,
                np.arange(1, 201),
            )
            for persistence, _ in infinite_rigid_refinement.schedule
        ]
    )
    assert np.all(fractionation_modal_errors < 5e-4)

    with pytest.raises(ValueError, match="modal cutoff"):
        evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(
            replace(infinite_rigid_refinement, modal_cutoff_converged=False),
            left_persistence_length=100.0,
            right_persistence_length=300.0,
            lengths=np.arange(1, 201),
        )

    nonunique = replace(high.left_law, single_sampled_crossover=False)
    monkeypatch.setattr(
        infinite_fractionation_module,
        "evaluate_chapter5_wlc_infinite_fractionation",
        lambda root, lengths: nonunique,
    )
    with pytest.raises(ValueError, match="unique sampled crossover"):
        evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(
            infinite_rigid_refinement,
            left_persistence_length=100.0,
            right_persistence_length=300.0,
            lengths=np.arange(1, 201),
        )
