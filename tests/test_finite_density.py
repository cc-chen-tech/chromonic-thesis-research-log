import numpy as np
import pytest


def test_parsons_lee_scale_matches_hard_rod_rescaling():
    from chromonic.finite_density import parsons_lee_scale

    assert parsons_lee_scale(0.0) == 1.0
    assert np.isclose(parsons_lee_scale(0.25), (1.0 - 3.0 * 0.25 / 4.0) / (1.0 - 0.25) ** 2)
    assert parsons_lee_scale(0.4) > parsons_lee_scale(0.25)


def test_parsons_lee_scale_derivative_matches_finite_difference():
    from chromonic.finite_density import (
        parsons_lee_scale,
        parsons_lee_scale_derivative,
    )

    packing_fraction = 0.2
    step = 1e-6
    numerical = (
        parsons_lee_scale(packing_fraction + step)
        - parsons_lee_scale(packing_fraction - step)
    ) / (2.0 * step)

    assert np.isclose(parsons_lee_scale_derivative(0.0), 1.25)
    assert np.isclose(parsons_lee_scale_derivative(packing_fraction), numerical)


def test_parsons_lee_scale_rejects_invalid_packing_fraction():
    from chromonic.finite_density import parsons_lee_scale

    for packing_fraction in (-0.1, 1.0, np.inf):
        with pytest.raises(ValueError):
            parsons_lee_scale(packing_fraction)


def test_packing_fraction_for_parsons_lee_excess_scale_inverts_scale():
    from chromonic.finite_density import (
        packing_fraction_for_parsons_lee_excess_scale,
        parsons_lee_scale,
    )

    target_phi = 0.25
    target_excess = parsons_lee_scale(target_phi) - 1.0

    assert packing_fraction_for_parsons_lee_excess_scale(0.0) == 0.0
    assert np.isclose(
        packing_fraction_for_parsons_lee_excess_scale(target_excess),
        target_phi,
    )


def test_packing_fraction_for_parsons_lee_excess_scale_rejects_invalid_targets():
    from chromonic.finite_density import packing_fraction_for_parsons_lee_excess_scale

    for target_excess_scale in (-0.1, np.inf):
        with pytest.raises(ValueError):
            packing_fraction_for_parsons_lee_excess_scale(target_excess_scale)


def test_parsons_lee_quadratic_log_factors_use_excess_scale():
    from chromonic.finite_density import (
        parsons_lee_quadratic_log_factors,
        parsons_lee_scale,
    )

    lengths = np.array([1.0, 2.0, 3.0])
    packing_fraction = 0.25
    strength = 0.5

    log_factors = parsons_lee_quadratic_log_factors(
        lengths,
        packing_fraction=packing_fraction,
        strength=strength,
    )

    expected = strength * (parsons_lee_scale(packing_fraction) - 1.0) * lengths**2
    assert np.allclose(log_factors, expected)
    assert np.allclose(
        parsons_lee_quadratic_log_factors(lengths, packing_fraction=0.0, strength=strength),
        np.zeros_like(lengths),
    )
    assert np.allclose(
        parsons_lee_quadratic_log_factors(lengths, packing_fraction=packing_fraction, strength=0.0),
        np.zeros_like(lengths),
    )


def test_parsons_lee_density_derivative_chemical_potential_shifts_are_length_resolved():
    from chromonic.finite_density import (
        parsons_lee_density_derivative_chemical_potential_shifts,
        parsons_lee_scale_derivative,
    )
    from chromonic.phase import project_length_residual

    lengths = np.arange(1, 5, dtype=float)
    packing_fraction = 0.2
    onsager_free_energy_density = -3.0
    packing_length_scale = 0.05

    shifts = parsons_lee_density_derivative_chemical_potential_shifts(
        lengths=lengths,
        packing_fraction=packing_fraction,
        onsager_free_energy_density=onsager_free_energy_density,
        packing_length_scale=packing_length_scale,
    )

    expected = (
        onsager_free_energy_density
        * parsons_lee_scale_derivative(packing_fraction)
        * packing_length_scale
        * lengths
    )
    projection = project_length_residual(lengths, shifts, basis_order=2)

    assert np.allclose(shifts, expected)
    assert np.allclose(projection.coefficients, np.array([0.0, expected[0]]), atol=1e-12)
    assert projection.max_reconstruction_residual < 1e-12
    assert np.allclose(
        parsons_lee_density_derivative_chemical_potential_shifts(
            lengths=lengths,
            packing_fraction=packing_fraction,
            onsager_free_energy_density=0.0,
            packing_length_scale=packing_length_scale,
        ),
        np.zeros_like(lengths),
    )


def test_parsons_lee_quadratic_log_factors_validate_inputs():
    from chromonic.finite_density import parsons_lee_quadratic_log_factors

    with pytest.raises(ValueError):
        parsons_lee_quadratic_log_factors(np.array([1.0, 0.0]), packing_fraction=0.2)
    with pytest.raises(ValueError):
        parsons_lee_quadratic_log_factors(np.array([1.0, 2.0]), packing_fraction=0.2, strength=np.nan)
    with pytest.raises(ValueError):
        parsons_lee_quadratic_log_factors(
            np.array([1.0, 2.0]),
            packing_fraction=0.2,
            length_scale=0.0,
        )
