from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_block_response_majorant import (
    evaluate_chapter6_arb_block_grand_response_majorant,
)


def _matrix_exponential(values):
    matrix = np.asarray(values, dtype=float)
    scaling = max(
        0,
        math.ceil(math.log2(np.linalg.norm(matrix, ord=np.inf) / 0.25)),
    )
    scaled = matrix / 2**scaling
    result = np.eye(matrix.shape[0])
    term = np.eye(matrix.shape[0])
    for order in range(1, 80):
        term = term @ scaled / order
        result += term
        if np.linalg.norm(term, ord=np.inf) < 1e-17:
            break
    for _ in range(scaling):
        result = result @ result
    return result


def test_scalar_majorant_matches_exact_all_length_response():
    tau = 0.7
    high = 0.4
    activity = 0.8
    density = 1.3
    result = evaluate_chapter6_arb_block_grand_response_majorant(
        base_comparison_matrix=[[-tau]],
        insertion_block_norm_matrix=[[high]],
        endpoint_block_index=0,
        activity_prefactor=activity,
        molecular_density=density,
        full_sphere_insertion_envelope_consumed=True,
    )

    ratio = math.exp(-tau)
    expected = (
        activity
        / density
        * high**2
        * ratio
        * (1.0 + ratio)
        / (1.0 - ratio) ** 3
    )
    assert result.closed
    assert result.normalized_grand_response_upper >= expected
    assert result.normalized_grand_response_upper / expected - 1.0 < 1e-10


def test_two_block_majorant_encloses_independent_matrix_sum():
    base = np.array(((-0.9, 0.12), (0.12, -1.4)))
    insertion = np.array(((0.3, 0.08), (0.08, 0.2)))
    activity = 0.7
    density = 1.1
    result = evaluate_chapter6_arb_block_grand_response_majorant(
        base_comparison_matrix=base,
        insertion_block_norm_matrix=insertion,
        endpoint_block_index=0,
        activity_prefactor=activity,
        molecular_density=density,
        full_sphere_insertion_envelope_consumed=True,
    )

    lifted = np.zeros((6, 6))
    lifted[0:2, 0:2] = base
    lifted[2:4, 2:4] = base
    lifted[4:6, 4:6] = base
    lifted[0:2, 2:4] = insertion
    lifted[2:4, 4:6] = insertion
    finite = 0.0
    for length in range(1, 201):
        finite += 2.0 * _matrix_exponential(length * lifted)[0, 4]
    finite *= activity / density

    assert result.closed
    assert result.normalized_grand_response_upper >= finite
    assert result.normalized_grand_response_upper - finite < 1e-10


@pytest.mark.parametrize(
    ("keyword", "value"),
    (
        ("base_comparison_matrix", [[0.1]]),
        ("insertion_block_norm_matrix", [[-1.0]]),
        ("endpoint_block_index", 2),
        ("activity_prefactor", 0.0),
        ("molecular_density", math.nan),
    ),
)
def test_majorant_rejects_malformed_inputs(keyword, value):
    arguments = {
        "base_comparison_matrix": [[-0.7]],
        "insertion_block_norm_matrix": [[0.4]],
        "endpoint_block_index": 0,
        "activity_prefactor": 0.8,
        "molecular_density": 1.3,
        "full_sphere_insertion_envelope_consumed": True,
    }
    arguments[keyword] = value
    with pytest.raises((TypeError, ValueError)):
        evaluate_chapter6_arb_block_grand_response_majorant(**arguments)


def test_missing_full_sphere_premise_fails_closed():
    result = evaluate_chapter6_arb_block_grand_response_majorant(
        base_comparison_matrix=[[-0.7]],
        insertion_block_norm_matrix=[[0.4]],
        endpoint_block_index=0,
        activity_prefactor=0.8,
        molecular_density=1.3,
        full_sphere_insertion_envelope_consumed=False,
    )
    assert not result.closed
    assert not result.full_sphere_insertion_envelope_consumed

    forged = replace(
        result,
        full_sphere_insertion_envelope_consumed=True,
    )
    assert not forged.closed
