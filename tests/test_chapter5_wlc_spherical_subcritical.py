import numpy as np
import pytest

from chromonic.chapter5_wlc_spherical_subcritical import (
    chapter5_wlc_l2_tensor_invariants,
    chapter5_wlc_tensor_cubic_potential,
    chapter5_wlc_uniaxial_field_tensor,
    evaluate_chapter5_wlc_spherical_subcritical_spinodal,
)
from chromonic.chapter5_wlc_subcritical import (
    P2_GAUNT_CUBIC,
    evaluate_chapter5_wlc_subcritical_spinodal,
)


def test_uniaxial_tensor_recovers_normalized_p2_moments():
    amplitude = -0.3
    director = np.array([1.0, 2.0, 3.0])
    tensor = chapter5_wlc_uniaxial_field_tensor(amplitude, director)
    invariants = chapter5_wlc_l2_tensor_invariants(tensor)

    assert np.trace(tensor) == pytest.approx(0.0, abs=2e-15)
    assert invariants.isotropic_second_moment == pytest.approx(amplitude**2)
    assert invariants.isotropic_third_moment == pytest.approx(
        P2_GAUNT_CUBIC * amplitude**3
    )
    assert invariants.biaxiality == pytest.approx(0.0, abs=2e-14)
    assert invariants.cubic_inequality_margin == pytest.approx(
        0.0,
        abs=2e-13,
    )


def test_maximally_biaxial_tensor_has_zero_cubic_invariant():
    tensor = np.diag([0.7, 0.0, -0.7])
    invariants = chapter5_wlc_l2_tensor_invariants(tensor)

    assert invariants.trace_cube == pytest.approx(0.0, abs=1e-15)
    assert invariants.isotropic_third_moment == pytest.approx(0.0, abs=1e-15)
    assert invariants.biaxiality == pytest.approx(1.0)
    assert invariants.cubic_inequality_margin > 0.0


def test_biaxiality_is_invariant_under_small_amplitude_rescaling():
    tensor = np.diag([1e-8, 0.0, -1e-8])
    invariants = chapter5_wlc_l2_tensor_invariants(tensor)

    assert invariants.biaxiality == pytest.approx(1.0)
    assert invariants.trace_cube == 0.0


@pytest.mark.parametrize(
    ("tensor", "message"),
    [
        (np.zeros((2, 2)), "3x3"),
        (np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), "symmetric"),
        (np.eye(3), "traceless"),
        (1e-13 * np.eye(3), "traceless"),
        (
            np.array(
                [[0.0, 1e-13, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            ),
            "symmetric",
        ),
        (np.diag([1.0 + 1.0j, 0.0, -1.0 - 1.0j]), "real"),
    ],
)
def test_tensor_invariants_reject_invalid_matrices(tensor, message):
    with pytest.raises(ValueError, match=message):
        chapter5_wlc_l2_tensor_invariants(tensor)


@pytest.mark.parametrize(
    ("amplitude", "director", "message"),
    [
        (np.nan, np.array([1.0, 0.0, 0.0]), "amplitude"),
        (0.2 + 0.1j, np.array([1.0, 0.0, 0.0]), "real"),
        (0.2, np.zeros(3), "director"),
        (0.2, np.ones(2), "director"),
        (0.2, np.array([1.0 + 0.1j, 0.0, 0.0]), "real"),
    ],
)
def test_uniaxial_tensor_rejects_invalid_controls(amplitude, director, message):
    with pytest.raises((TypeError, ValueError), match=message):
        chapter5_wlc_uniaxial_field_tensor(amplitude, director)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_uniaxial_director_normalization_is_scale_robust(scale):
    tensor = chapter5_wlc_uniaxial_field_tensor(
        0.2,
        np.array([scale, 0.0, 0.0]),
    )
    reference = chapter5_wlc_uniaxial_field_tensor(
        0.2,
        np.array([1.0, 0.0, 0.0]),
    )

    assert np.allclose(tensor, reference, rtol=0.0, atol=0.0)


def test_zero_meanfield_recovers_existing_scalar_subcritical_state():
    spherical = evaluate_chapter5_wlc_spherical_subcritical_spinodal(
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        maier_saupe_strength=0.0,
        persistence_length=10.0,
    )
    scalar = evaluate_chapter5_wlc_subcritical_spinodal(
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
    )

    assert spherical.unified_spinodal.molecular_density == pytest.approx(
        scalar.spinodal.molecular_density
    )
    assert spherical.cubic_residual_coefficient == pytest.approx(
        scalar.cubic_residual_coefficient
    )
    assert spherical.source_subcritical.cubic_residual_coefficient == pytest.approx(
        scalar.cubic_residual_coefficient
    )
    assert spherical.onsager_gain_fraction == pytest.approx(1.0)
    assert spherical.meanfield_gain_fraction == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("excluded", "strength"),
    [(0.7, 0.4), (0.0, 0.4), (0.7, 1.0)],
)
def test_unified_cubic_coefficient_is_positive_and_matches_effective_source(
    excluded,
    strength,
):
    state = evaluate_chapter5_wlc_spherical_subcritical_spinodal(
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=excluded,
        maier_saupe_strength=strength,
        persistence_length=10.0,
    )
    direct = (
        3.0
        * (np.pi * excluded / 16.0 + strength / 5.0)
        * P2_GAUNT_CUBIC
        * state.cubic_partition_density
    )

    assert state.cubic_residual_coefficient == pytest.approx(direct)
    assert state.cubic_residual_coefficient == pytest.approx(
        state.source_subcritical.cubic_residual_coefficient
    )
    assert state.cubic_residual_coefficient > 0.0
    assert state.selected_symmetry == "prolate_uniaxial"
    assert state.onsager_gain_fraction + state.meanfield_gain_fraction == pytest.approx(
        1.0
    )


@pytest.mark.parametrize(
    ("excluded", "strength", "message"),
    [
        (-0.1, 0.2, "excluded_volume_scale"),
        (0.1, -0.2, "maier_saupe_strength"),
        (0.0, 0.0, "at least one"),
        (np.nan, 0.2, "excluded_volume_scale"),
    ],
)
def test_spherical_subcritical_rejects_invalid_couplings(
    excluded,
    strength,
    message,
):
    with pytest.raises(ValueError, match=message):
        evaluate_chapter5_wlc_spherical_subcritical_spinodal(
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=excluded,
            maier_saupe_strength=strength,
            persistence_length=10.0,
        )


def test_tensor_cubic_potential_selects_prolate_at_fixed_norm():
    state = evaluate_chapter5_wlc_spherical_subcritical_spinodal(
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        maier_saupe_strength=0.4,
        persistence_length=10.0,
    )
    amplitude = 0.2
    prolate = chapter5_wlc_uniaxial_field_tensor(
        -amplitude,
        np.array([0.0, 0.0, 1.0]),
    )
    oblate = chapter5_wlc_uniaxial_field_tensor(
        amplitude,
        np.array([0.0, 0.0, 1.0]),
    )
    trace_square = np.trace(prolate @ prolate)
    biaxial_eigenvalue = np.sqrt(trace_square / 2.0)
    biaxial = np.diag(
        [biaxial_eigenvalue, 0.0, -biaxial_eigenvalue]
    )
    prolate_potential = chapter5_wlc_tensor_cubic_potential(state, prolate)
    biaxial_potential = chapter5_wlc_tensor_cubic_potential(state, biaxial)
    oblate_potential = chapter5_wlc_tensor_cubic_potential(state, oblate)

    assert np.trace(biaxial @ biaxial) == pytest.approx(trace_square)
    assert prolate_potential == pytest.approx(
        -state.cubic_residual_coefficient * amplitude**3 / 3.0
    )
    assert oblate_potential == pytest.approx(
        state.cubic_residual_coefficient * amplitude**3 / 3.0
    )
    assert prolate_potential < biaxial_potential < oblate_potential


def test_sphere_quadrature_reconstructs_generic_tensor_moments():
    raw = np.array(
        [[0.8, -0.3, 0.2], [-0.3, -0.1, 0.4], [0.2, 0.4, -0.7]]
    )
    tensor = raw - np.trace(raw) * np.eye(3) / 3.0
    invariants = chapter5_wlc_l2_tensor_invariants(tensor)
    nodes, node_weights = np.polynomial.legendre.leggauss(24)
    azimuth_count = 72
    azimuths = 2.0 * np.pi * np.arange(azimuth_count) / azimuth_count
    transverse = np.sqrt(1.0 - nodes[:, None] ** 2)
    directions = np.stack(
        [
            (transverse * np.cos(azimuths)[None, :]).ravel(),
            (transverse * np.sin(azimuths)[None, :]).ravel(),
            np.broadcast_to(
                nodes[:, None],
                (len(nodes), azimuth_count),
            ).ravel(),
        ],
        axis=1,
    )
    weights = np.broadcast_to(
        (node_weights / (2.0 * azimuth_count))[:, None],
        (len(nodes), azimuth_count),
    ).ravel()
    field = np.einsum("ni,ij,nj->n", directions, tensor, directions)

    assert np.dot(weights, field**2) == pytest.approx(
        invariants.isotropic_second_moment,
        abs=2e-14,
    )
    assert np.dot(weights, field**3) == pytest.approx(
        invariants.isotropic_third_moment,
        abs=2e-14,
    )


def test_random_traceless_tensors_satisfy_cubic_bound():
    generator = np.random.default_rng(94731)
    for _ in range(100):
        raw = generator.normal(size=(3, 3))
        symmetric = 0.5 * (raw + raw.T)
        tensor = symmetric - np.trace(symmetric) * np.eye(3) / 3.0
        invariants = chapter5_wlc_l2_tensor_invariants(tensor)

        assert invariants.cubic_inequality_margin >= -2e-12
        assert -2e-12 <= invariants.biaxiality <= 1.0 + 2e-12
