from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter5_wlc_infinite_fractionation import (
    evaluate_chapter5_wlc_infinite_fractionation,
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
