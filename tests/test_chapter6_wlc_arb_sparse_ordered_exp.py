from __future__ import annotations

from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_sparse_ordered_exp import (
    evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series,
)
from chromonic import chapter6_wlc_correlated_response as response_module
from chromonic.chapter6_wlc_correlated_response import (
    _arb_dense_ordered_two_insertion_aggregate_series,
    _arb_ordered_two_insertion_aggregate_series,
)


def _symmetric(values, arb_mat):
    size = len(values)
    matrix = arb_mat(size, size)
    for row in range(size):
        for column in range(size):
            matrix[row, column] = values[row][column]
    return matrix


def _scalar_ball(midpoint, radius, arb, arb_mat):
    matrix = arb_mat(1, 1)
    matrix[0, 0] = arb(str(midpoint), str(radius))
    return matrix


def _compare_sparse_with_dense(blocks, first, second):
    _, arb_mat, _ = _load_flint()
    dense, dense_closed = _arb_dense_ordered_two_insertion_aggregate_series(
        blocks=blocks,
        first_direction=first,
        second_direction=second,
        precision_bits=128,
        arb_mat=arb_mat,
    )
    sparse = evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
        common_generator_coefficient_blocks=blocks,
        first_direction_ball=first,
        second_direction_ball=second,
        precision_bits=128,
    )

    assert dense_closed
    assert sparse.closed
    assert sparse.order == 2
    assert sparse.block_size == blocks[0].nrows()
    assert not sparse.infinite_length_sum_certified
    assert all(
        sparse_value.overlaps(dense_value)
        for sparse_value, dense_value in zip(
            sparse.aggregate_series,
            dense,
        )
    )


def test_production_ordered_exp_routes_through_sparse_backend(monkeypatch):
    arb, arb_mat, _ = _load_flint()
    blocks = (
        _symmetric(((arb("-0.8"),),), arb_mat),
        _symmetric(((arb("0.12"),),), arb_mat),
        _symmetric(((arb("-0.01"),),), arb_mat),
    )
    first = _symmetric(((arb("0.2"),),), arb_mat)
    second = _symmetric(((arb("-0.3"),),), arb_mat)
    calls = 0
    original = (
        response_module
        .evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series
    )

    def counted(**kwargs):
        nonlocal calls
        calls += 1
        return original(**kwargs)

    monkeypatch.setattr(
        response_module,
        "evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series",
        counted,
    )

    production, production_closed = (
        _arb_ordered_two_insertion_aggregate_series(
            blocks=blocks,
            first_direction=first,
            second_direction=second,
            precision_bits=128,
            arb_mat=arb_mat,
        )
    )
    sparse = evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
        common_generator_coefficient_blocks=blocks,
        first_direction_ball=first,
        second_direction_ball=second,
        precision_bits=128,
    )

    assert production_closed
    assert calls == 1
    assert all(
        production_value.overlaps(sparse_value)
        for production_value, sparse_value in zip(
            production,
            sparse.aggregate_series,
        )
    )


def test_sparse_ordered_exp_matches_dense_commuting_scalar():
    arb, arb_mat, _ = _load_flint()
    blocks = (
        _symmetric(((arb("-0.8"),),), arb_mat),
        _symmetric(((arb("0.12"),),), arb_mat),
        _symmetric(((arb("-0.01"),),), arb_mat),
    )

    _compare_sparse_with_dense(
        blocks,
        _symmetric(((arb("0.2"),),), arb_mat),
        _symmetric(((arb("-0.3"),),), arb_mat),
    )


def test_sparse_ordered_exp_matches_dense_noncommuting_matrices():
    arb, arb_mat, _ = _load_flint()
    blocks = (
        _symmetric(
            ((arb("-0.8"), arb("0.04")), (arb("0.04"), arb("-1.3"))),
            arb_mat,
        ),
        _symmetric(
            ((arb("0.12"), arb("0.03")), (arb("0.03"), arb("-0.05"))),
            arb_mat,
        ),
        _symmetric(
            ((arb("-0.01"), arb("0.005")), (arb("0.005"), arb("0.02"))),
            arb_mat,
        ),
    )
    first = _symmetric(
        ((arb("0.2"), arb("0.07")), (arb("0.07"), arb("-0.03"))),
        arb_mat,
    )
    second = _symmetric(
        ((arb("-0.08"), arb("0.05")), (arb("0.05"), arb("0.15"))),
        arb_mat,
    )

    _compare_sparse_with_dense(blocks, first, second)


def test_sparse_ordered_exp_can_read_a_nonzero_endpoint():
    arb, arb_mat, _ = _load_flint()
    blocks = (
        _symmetric(
            (
                (arb("-0.8"), arb("0.05")),
                (arb("0.05"), arb("-1.2")),
            ),
            arb_mat,
        ),
        _symmetric(
            (
                (arb("0.1"), arb("0.02")),
                (arb("0.02"), arb("-0.04")),
            ),
            arb_mat,
        ),
        _symmetric(
            (
                (arb("-0.01"), arb("0.003")),
                (arb("0.003"), arb("0.02")),
            ),
            arb_mat,
        ),
    )
    first = _symmetric(
        ((arb("0.2"), arb("0.03")), (arb("0.03"), arb("0.1"))),
        arb_mat,
    )
    second = _symmetric(
        ((arb("0.1"), arb("0.04")), (arb("0.04"), arb("0.15"))),
        arb_mat,
    )
    sparse = evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
        common_generator_coefficient_blocks=blocks,
        first_direction_ball=first,
        second_direction_ball=second,
        precision_bits=128,
        output_row=1,
        output_column=0,
    )
    dense, dense_closed = _arb_dense_ordered_two_insertion_aggregate_series(
        blocks=blocks,
        first_direction=first,
        second_direction=second,
        precision_bits=128,
        arb_mat=arb_mat,
        output_row=1,
        output_column=0,
    )

    assert sparse.closed
    assert dense_closed
    assert all(
        sparse_value.overlaps(dense_value)
        for sparse_value, dense_value in zip(sparse.aggregate_series, dense)
    )


def test_sparse_interval_encloses_dense_point_samples():
    arb, arb_mat, _ = _load_flint()
    interval_blocks = (
        _scalar_ball("-0.8", "0.02", arb, arb_mat),
        _scalar_ball("0.12", "0.01", arb, arb_mat),
        _scalar_ball("-0.01", "0.002", arb, arb_mat),
    )
    interval_first = _scalar_ball("0.2", "0.015", arb, arb_mat)
    interval_second = _scalar_ball("-0.3", "0.02", arb, arb_mat)
    sparse = evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
        common_generator_coefficient_blocks=interval_blocks,
        first_direction_ball=interval_first,
        second_direction_ball=interval_second,
        precision_bits=128,
    )

    for offset in ("-1", "0", "1"):
        factor = arb(offset)
        point_blocks = tuple(
            _scalar_ball(
                float(block[0, 0].mid())
                + float(factor) * float(block[0, 0].rad()),
                "0",
                arb,
                arb_mat,
            )
            for block in interval_blocks
        )
        point_first = _scalar_ball(
            float(interval_first[0, 0].mid())
            + float(factor) * float(interval_first[0, 0].rad()),
            "0",
            arb,
            arb_mat,
        )
        point_second = _scalar_ball(
            float(interval_second[0, 0].mid())
            - float(factor) * float(interval_second[0, 0].rad()),
            "0",
            arb,
            arb_mat,
        )
        dense, dense_closed = (
            _arb_dense_ordered_two_insertion_aggregate_series(
                blocks=point_blocks,
                first_direction=point_first,
                second_direction=point_second,
                precision_bits=128,
                arb_mat=arb_mat,
            )
        )

        assert dense_closed
        assert all(
            interval_value.overlaps(point_value)
            for interval_value, point_value in zip(
                sparse.aggregate_series,
                dense,
            )
        )
