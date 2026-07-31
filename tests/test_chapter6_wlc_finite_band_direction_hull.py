from __future__ import annotations

import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_finite_band_direction_hull import (
    evaluate_chapter6_arb_finite_band_energy_direction_hull,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required",
)


def test_energy_direction_hull_contains_unit_coefficient_combinations():
    gaunt10 = np.array([[1.0, 0.25], [0.25, -0.5]])
    gaunt12 = np.array([[0.2, -0.4], [-0.4, 0.7]])
    weights = (0.04, 0.01)
    result = evaluate_chapter6_arb_finite_band_energy_direction_hull(
        gaunt_matrices=(gaunt10, gaunt12),
        interaction_weights=weights,
        degrees=(10, 12),
        precision_bits=128,
    )

    assert result.closed
    assert result.degrees == (10, 12)
    assert result.every_unit_energy_direction_enclosed
    assert result.binary64_inputs_enclosed
    for angle in np.linspace(0.0, 2.0 * math.pi, 33):
        coefficients = (math.cos(angle), math.sin(angle))
        direction = sum(
            (
                -coefficient * math.sqrt(weight) * gaunt
                for coefficient, weight, gaunt in zip(
                    coefficients,
                    weights,
                    (gaunt10, gaunt12),
                )
            ),
            np.zeros((2, 2)),
        )
        for row in range(2):
            for column in range(2):
                assert result.energy_direction_ball[row, column].contains(
                    float(direction[row, column])
                )
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_energy_direction_hull_rejects_duplicate_or_odd_degrees():
    matrices = (np.eye(2), np.eye(2))

    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_chapter6_arb_finite_band_energy_direction_hull(
            gaunt_matrices=matrices,
            interaction_weights=(1.0, 1.0),
            degrees=(10, 10),
        )
    with pytest.raises(ValueError, match="even"):
        evaluate_chapter6_arb_finite_band_energy_direction_hull(
            gaunt_matrices=matrices,
            interaction_weights=(1.0, 1.0),
            degrees=(10, 11),
        )
