import numpy as np
import pytest


def test_affine_length_projection_recovers_constant_and_linear_terms():
    from chromonic.aggregate_corrections import affine_length_projection

    lengths = np.arange(1, 6, dtype=float)
    values = 0.75 - 0.2 * lengths

    projection = affine_length_projection(lengths, values)

    assert projection.basis_names == ("1", "l")
    assert np.allclose(projection.coefficients, np.array([0.75, -0.2]))
    assert np.allclose(projection.projected, values)
    assert projection.max_residual < 1e-12


def test_remove_affine_length_gauge_removes_constant_and_linear_components():
    from chromonic.aggregate_corrections import (
        affine_length_projection,
        remove_affine_length_gauge,
    )

    lengths = np.arange(1, 6, dtype=float)
    raw_values = lengths**2

    residual = remove_affine_length_gauge(lengths, raw_values)
    residual_projection = affine_length_projection(lengths, residual)

    assert not np.allclose(residual, np.zeros_like(lengths))
    assert np.allclose(residual_projection.coefficients, np.zeros(2), atol=1e-12)


def test_power_law_length_log_factors_can_remove_affine_gauge():
    from chromonic.aggregate_corrections import (
        affine_length_projection,
        power_law_length_log_factors,
    )

    lengths = np.arange(1, 6, dtype=float)
    raw = power_law_length_log_factors(
        lengths,
        amplitude=0.25,
        exponent=2.0,
        remove_affine_gauge=False,
    )
    gauge_free = power_law_length_log_factors(
        lengths,
        amplitude=0.25,
        exponent=2.0,
        remove_affine_gauge=True,
    )

    assert np.allclose(raw, 0.25 * lengths**2)
    assert not np.allclose(raw, gauge_free)
    assert np.allclose(
        affine_length_projection(lengths, gauge_free).coefficients,
        np.zeros(2),
        atol=1e-12,
    )


def test_power_law_length_log_factors_zeroes_affine_shapes_when_gauge_free():
    from chromonic.aggregate_corrections import power_law_length_log_factors

    lengths = np.arange(1, 6, dtype=float)

    assert np.allclose(
        power_law_length_log_factors(lengths, amplitude=3.0, exponent=0.0, remove_affine_gauge=True),
        np.zeros_like(lengths),
    )
    assert np.allclose(
        power_law_length_log_factors(lengths, amplitude=3.0, exponent=1.0, remove_affine_gauge=True),
        np.zeros_like(lengths),
    )


def test_bounded_gauge_free_power_law_log_factors_normalize_max_abs():
    from chromonic.aggregate_corrections import (
        affine_length_projection,
        bounded_gauge_free_power_law_log_factors,
    )

    lengths = np.arange(1, 6, dtype=float)

    values = bounded_gauge_free_power_law_log_factors(
        lengths,
        exponent=3.0,
        max_abs_log_factor=0.75,
    )

    assert np.isclose(np.max(np.abs(values)), 0.75)
    assert np.allclose(affine_length_projection(lengths, values).coefficients, np.zeros(2), atol=1e-12)


def test_bounded_gauge_free_power_law_log_factors_handles_zero_and_affine_shapes():
    from chromonic.aggregate_corrections import bounded_gauge_free_power_law_log_factors

    lengths = np.arange(1, 6, dtype=float)

    assert np.allclose(
        bounded_gauge_free_power_law_log_factors(lengths, exponent=3.0, max_abs_log_factor=0.0),
        np.zeros_like(lengths),
    )
    assert np.allclose(
        bounded_gauge_free_power_law_log_factors(lengths, exponent=1.0, max_abs_log_factor=1.0),
        np.zeros_like(lengths),
    )


def test_bounded_gauge_free_power_law_log_factors_validate_inputs():
    from chromonic.aggregate_corrections import bounded_gauge_free_power_law_log_factors

    with pytest.raises(ValueError):
        bounded_gauge_free_power_law_log_factors(np.array([1.0, 0.0]), exponent=2.0, max_abs_log_factor=1.0)
    with pytest.raises(ValueError):
        bounded_gauge_free_power_law_log_factors(np.array([1.0, 2.0]), exponent=np.nan, max_abs_log_factor=1.0)
    with pytest.raises(ValueError):
        bounded_gauge_free_power_law_log_factors(np.array([1.0, 2.0]), exponent=2.0, max_abs_log_factor=-1.0)
    with pytest.raises(ValueError):
        bounded_gauge_free_power_law_log_factors(
            np.array([1.0, 2.0]),
            exponent=2.0,
            max_abs_log_factor=1.0,
            length_scale=0.0,
        )


def test_bounded_gauge_free_saturating_log_factors_normalize_max_abs():
    from chromonic.aggregate_corrections import (
        affine_length_projection,
        bounded_gauge_free_saturating_log_factors,
    )

    lengths = np.arange(1, 6, dtype=float)

    values = bounded_gauge_free_saturating_log_factors(
        lengths,
        screening_length=2.0,
        max_abs_log_factor=0.75,
    )

    assert np.isclose(np.max(np.abs(values)), 0.75)
    assert np.allclose(affine_length_projection(lengths, values).coefficients, np.zeros(2), atol=1e-12)


def test_bounded_gauge_free_saturating_log_factors_handles_zero_cap():
    from chromonic.aggregate_corrections import bounded_gauge_free_saturating_log_factors

    lengths = np.arange(1, 6, dtype=float)

    assert np.allclose(
        bounded_gauge_free_saturating_log_factors(
            lengths,
            screening_length=2.0,
            max_abs_log_factor=0.0,
        ),
        np.zeros_like(lengths),
    )


def test_bounded_gauge_free_saturating_log_factors_validate_inputs():
    from chromonic.aggregate_corrections import bounded_gauge_free_saturating_log_factors

    with pytest.raises(ValueError):
        bounded_gauge_free_saturating_log_factors(
            np.array([1.0, 0.0]),
            screening_length=2.0,
            max_abs_log_factor=1.0,
        )
    with pytest.raises(ValueError):
        bounded_gauge_free_saturating_log_factors(
            np.array([1.0, 2.0]),
            screening_length=0.0,
            max_abs_log_factor=1.0,
        )
    with pytest.raises(ValueError):
        bounded_gauge_free_saturating_log_factors(
            np.array([1.0, 2.0]),
            screening_length=2.0,
            max_abs_log_factor=-1.0,
        )


def test_power_law_length_log_factors_validate_inputs():
    from chromonic.aggregate_corrections import power_law_length_log_factors

    with pytest.raises(ValueError):
        power_law_length_log_factors(np.array([1.0, 0.0]), amplitude=1.0, exponent=2.0)
    with pytest.raises(ValueError):
        power_law_length_log_factors(np.array([1.0, 2.0]), amplitude=np.nan, exponent=2.0)
    with pytest.raises(ValueError):
        power_law_length_log_factors(np.array([1.0, 2.0]), amplitude=1.0, exponent=np.inf)
    with pytest.raises(ValueError):
        power_law_length_log_factors(
            np.array([1.0, 2.0]),
            amplitude=1.0,
            exponent=2.0,
            length_scale=0.0,
        )
