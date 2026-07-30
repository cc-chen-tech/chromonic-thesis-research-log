from __future__ import annotations

import numpy as np

from chromonic.chapter6_wlc_c2_centered_embedding import (
    evaluate_chapter6_arb_centered_generator_embedding,
)


def test_centered_embedding_encloses_exact_diagonal_frobenius_map():
    directions = (
        np.diag([1.0, 0.0]),
        np.diag([0.0, 2.0]),
    )

    result = evaluate_chapter6_arb_centered_generator_embedding(
        generator_direction_matrices=directions,
        multiplier_linear_coefficients=(0.0, 0.0),
        precision_bits=128,
    )

    assert result.closed
    assert result.coordinate_dimension == 2
    assert result.angular_dimension == 2
    assert result.centered_frobenius_embedding_upper >= 2.0
    assert result.centered_frobenius_embedding_upper < 2.000000000001
    assert result.centered_individual_operator_rss_upper >= 2.0
    assert result.centered_operator_embedding_upper >= 2.0
    assert result.centered_operator_embedding_upper < 2.000000000001


def test_centered_embedding_detects_scalar_multiplier_cancellation():
    result = evaluate_chapter6_arb_centered_generator_embedding(
        generator_direction_matrices=(np.eye(2),),
        multiplier_linear_coefficients=(1.0,),
        precision_bits=128,
    )

    assert result.closed
    assert result.centered_frobenius_embedding_upper < 1e-12
    assert result.centered_operator_embedding_upper < 1e-12
