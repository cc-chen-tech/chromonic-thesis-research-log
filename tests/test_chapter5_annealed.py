import numpy as np


def test_annealed_isotropic_state_obeys_finite_mass_action_sum():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
    )
    from chromonic.odf import axisymmetric_grid

    state = evaluate_chapter5_annealed_isotropic_state(
        grid=axisymmetric_grid(32),
        molecular_density=0.8,
        length_cutoff=12,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )

    assert np.isclose(
        np.dot(state.functional.lengths, state.functional.aggregate_densities),
        0.8,
        rtol=0.0,
        atol=1e-11,
    )
    expected = np.exp(-1.4) * state.geometric_ratio ** state.functional.lengths
    assert np.allclose(state.functional.aggregate_densities, expected, rtol=1e-12)
    assert np.max(np.abs(state.reaction_residuals)) < 3e-4
    assert state.tail_exponent == np.log(state.geometric_ratio)


def test_annealed_isotropic_large_cutoff_matches_infinite_geometric_sums():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
    )
    from chromonic.odf import axisymmetric_grid

    state = evaluate_chapter5_annealed_isotropic_state(
        grid=axisymmetric_grid(32),
        molecular_density=0.35,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )
    ratio = state.geometric_ratio
    expected_molecular = np.exp(-1.4) * ratio / (1.0 - ratio) ** 2
    expected_aggregate = np.exp(-1.4) * ratio / (1.0 - ratio)
    expected_pressure = expected_aggregate + 0.2 * (np.pi / 4.0) * 0.35**2

    assert ratio < 0.8
    assert np.isclose(expected_molecular, 0.35, rtol=1e-10)
    assert np.isclose(
        state.functional.aggregate_density,
        expected_aggregate,
        rtol=1e-10,
    )
    assert np.isclose(
        state.functional.osmotic_pressure,
        expected_pressure,
        rtol=3e-4,
    )
    assert state.tail_normalizability_status == "annealed_tail_normalizable"
