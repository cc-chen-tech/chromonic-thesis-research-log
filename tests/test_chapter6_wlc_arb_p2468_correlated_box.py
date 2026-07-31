from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from chromonic import chapter6_wlc_arb_p2468_box as box_module
from chromonic.chapter6_wlc_arb_p2468_box import (
    Chapter6ArbCorrelatedDirectionPath,
    Chapter6ArbP2468CorrelatedBoxCell,
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_two_high_cell,
)


def _closed_correlated_cell():
    return Chapter6ArbP2468CorrelatedBoxCell(
        coordinate_bounds=((-1.0, 0.0),) * 4,
        coordinate_balls=(object(),) * 4,
        affine_multiplier_slopes=(0.0,) * 4,
        lambda_predictor=1.0,
        lambda_domain_ball=object(),
        lambda_newton_image_ball=object(),
        generator_displacement_upper_bound=0.1,
        lambda_displacement_upper_bound=0.1,
        spectral_gap_lower=0.2,
        infinite_geometric_split_length=0,
        susceptibility_ball=4.0,
        activity_ball=object(),
        target_molecular_density_ball=2.0,
        correlated_common_generator_block_families=(
            (object(), object(), object(), object()),
        )
        * 20,
        directional_jets=(_ClosedJet(),) * 20,
        precision_bits=128,
        common_derivative_order=3,
        lambda_interval_newton_enclosed=True,
        susceptibility_positive=True,
        every_correlated_directional_jet_enclosed=True,
        aggregate_length_tail_enclosed=True,
        infinite_length_sum_certified=False,
        length_cutoff_removed=False,
        multiplier_taylor_enclosed=True,
        correlated_common_paths_enclosed=True,
        p2468_correlated_box_cell_enclosed=True,
        p2468_full_box_tensor_enclosed=False,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_arb_p2468_correlated_box_cell_enclosed",
    )


def test_correlated_box_cell_closes_only_the_twenty_common_directions():
    cell = _closed_correlated_cell()

    assert cell.direction_count == 20
    assert cell.closed
    assert not cell.p2468_full_box_tensor_enclosed
    assert not cell.continuum_source_enclosed


def test_quadratic_correlated_box_closes_only_ten_second_order_paths():
    cell = _closed_correlated_cell()
    cell = replace(
        cell,
        correlated_common_generator_block_families=(
            (object(), object(), object()),
        )
        * 10,
        directional_jets=(_ClosedJet(),) * 10,
        common_derivative_order=2,
    )

    assert cell.direction_count == 10
    assert cell.closed


class _ClosedJet:
    closed = True
    spectral_gap_lower = 0.2
    infinite_length_sum_certified = False
    length_cutoff_removed = False


class _FiniteBall:
    def is_finite(self):
        return True


class _NonfiniteBall:
    def is_finite(self):
        return False


def test_quadratic_correlated_path_requires_finite_normalized_second_response():
    path = Chapter6ArbCorrelatedDirectionPath(
        common_derivative_order=2,
        generator_coefficient_blocks=(object(),) * 3,
        multiplier_coefficient_balls=(object(),) * 3,
        substituted_mass_residual_balls=(object(),) * 2,
        normalized_second_derivative_ball=_FiniteBall(),
        spectral_gap_lower=0.2,
        infinite_length_sum_certified=False,
        length_cutoff_removed=False,
        base_mass_enclosed=True,
        susceptibility_positive=True,
        mass_residuals_enclosed=(True, True),
        correlated_direction_path_enclosed=True,
    )

    assert path.closed
    assert not replace(
        path,
        normalized_second_derivative_ball=_NonfiniteBall(),
    ).closed


def test_quadratic_correlated_path_includes_predictor_second_coefficient(
    monkeypatch,
):
    arb, arb_mat, _ = box_module._load_flint()
    zero_matrix = arb_mat(1, 1)
    finite = SimpleNamespace(
        mass_coefficient_balls=(arb(0), arb(0), arb(0)),
        aggregate_coefficient_balls=(arb(0), arb(0), arb(0)),
    )
    tail = SimpleNamespace(
        mass_coefficient_tail_bounds=(arb(0), arb(0), arb(0)),
        aggregate_coefficient_tail_bounds=(arb(0), arb(0), arb(0)),
        spectral_gap_lower=0.2,
    )
    monkeypatch.setattr(
        box_module,
        "_generator_blocks_with_predictor",
        lambda _parameter, _known, _coefficients, order, _arb_mat: (
            zero_matrix,
        )
        * (order + 1),
    )
    monkeypatch.setattr(
        box_module,
        "_mass_from_generator_blocks_with_tail",
        lambda *_args, **_kwargs: (finite, tail),
    )

    path = box_module._evaluate_quadratic_correlated_direction_path(
        direction=(1, 0, 0, 0),
        parameter_generator=zero_matrix,
        direction_matrices=(zero_matrix,) * 4,
        predictor_direction_coefficients=(arb(0), arb(0), arb(3)),
        lambda_newton=arb(0),
        activity_ball=arb(1),
        target_ball=arb(2),
        base_tail=tail,
        base_finite=finite,
        base_residual=arb(0),
        susceptibility=arb(1),
        spectral_gap_lower=0.2,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=False,
        infinite_geometric_split_length=0,
        arb=arb,
        arb_mat=arb_mat,
    )

    assert path.normalized_second_derivative_ball.contains(6)


def test_correlated_box_forwards_two_high_tensor_to_checked_common_paths(
    monkeypatch,
):
    cell = _closed_correlated_cell()
    sentinel = object()
    monkeypatch.setattr(
        box_module,
        "evaluate_chapter6_arb_correlated_two_high_quadratic_tensor",
        lambda **kwargs: (
            sentinel
            if kwargs["common_generator_block_families"]
            is cell.correlated_common_generator_block_families
            and kwargs["certified_mass_susceptibility_ball"] == 2.0
            else None
        ),
    )

    result = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
        cell,
        first_high_direction_ball=object(),
        second_high_direction_ball=object(),
    )

    assert result is sentinel


def test_correlated_box_evaluator_fails_closed_before_arb_setup():
    with pytest.raises(TypeError, match="multiplier_taylor"):
        evaluate_chapter6_arb_p2468_correlated_box_cell(
            generator=np.eye(2),
            gaunt_matrices=(np.eye(2),) * 4,
            interaction_weights=(1.0,) * 4,
            activity_prefactor=1.0,
            target_molecular_density=1.0,
            coordinate_bounds=((-0.1, 0.1),) * 4,
            lambda_predictor=1.0,
            lambda_domain_radius=0.1,
            reference_spectral_gap=1.0,
            source_lambda=1.0,
            affine_multiplier_slopes=(0.0,) * 4,
            multiplier_taylor=object(),
            frame=object(),
        )


def test_quadratic_correlated_box_evaluator_fails_closed_before_arb_setup():
    with pytest.raises(TypeError, match="multiplier_taylor"):
        evaluate_chapter6_arb_p2468_correlated_box_cell(
            generator=np.eye(2),
            gaunt_matrices=(np.eye(2),) * 4,
            interaction_weights=(1.0,) * 4,
            activity_prefactor=1.0,
            target_molecular_density=1.0,
            coordinate_bounds=((-0.1, 0.1),) * 4,
            lambda_predictor=1.0,
            lambda_domain_radius=0.1,
            reference_spectral_gap=1.0,
            source_lambda=1.0,
            affine_multiplier_slopes=(0.0,) * 4,
            multiplier_taylor=object(),
            frame=object(),
            common_derivative_order=2,
        )


def test_correlated_box_forwards_generator_uncertainty(monkeypatch):
    sentinel = _closed_correlated_cell()
    radius = np.full((2, 2), 0.01)
    captured = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(
        box_module,
        "_evaluate_chapter6_arb_p2468_box_cell",
        fake,
    )
    result = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=np.eye(2),
        gaunt_matrices=(np.eye(2),) * 4,
        interaction_weights=(1.0,) * 4,
        activity_prefactor=1.0,
        target_molecular_density=1.0,
        coordinate_bounds=((-0.1, 0.1),) * 4,
        lambda_predictor=1.0,
        lambda_domain_radius=0.1,
        reference_spectral_gap=1.0,
        source_lambda=1.0,
        affine_multiplier_slopes=(0.0,) * 4,
        multiplier_taylor=object(),
        frame=object(),
        generator_entrywise_radius=radius,
        additional_generator_norm_uncertainty=0.02,
    )

    assert result is sentinel
    assert captured["generator_entrywise_radius"] is radius
    assert captured["additional_generator_norm_uncertainty"] == 0.02


def test_correlated_box_forwards_target_density_radius(monkeypatch):
    sentinel = _closed_correlated_cell()
    captured = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(
        box_module,
        "_evaluate_chapter6_arb_p2468_box_cell",
        fake,
    )
    result = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=np.eye(2),
        gaunt_matrices=(np.eye(2),) * 4,
        interaction_weights=(1.0,) * 4,
        activity_prefactor=1.0,
        target_molecular_density=2.0,
        target_molecular_density_radius=1e-6,
        coordinate_bounds=((-0.1, 0.1),) * 4,
        lambda_predictor=1.0,
        lambda_domain_radius=0.1,
        reference_spectral_gap=1.0,
        source_lambda=1.0,
        affine_multiplier_slopes=(0.0,) * 4,
        multiplier_taylor=object(),
        frame=object(),
    )

    assert result is sentinel
    assert captured["target_molecular_density_radius"] == 1e-6
