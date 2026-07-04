import numpy as np

from chromonic import hessian
from chromonic.hessian import bordered_hessian_check
from chromonic.isotropic import (
    rotation_distribution,
    stack_only_distribution,
    translation_distribution,
)


def chapter3_distributions():
    return {
        "stack": stack_only_distribution(
            total_molecules=1000.0,
            beta=1.0,
            stacking_energy=1.4,
            lmax=10,
        ),
        "translation": translation_distribution(
            total_molecules=1000.0,
            beta=1.0,
            stacking_energy=1.4,
            theta=0.1,
            lmax=10,
        ),
        "rotation": rotation_distribution(
            total_molecules=1000.0,
            beta=1.0,
            stacking_energy=1.4,
            theta=0.01,
            gamma=0.5,
            lmax=10,
        ),
    }


def test_bordered_hessian_leading_minors_are_negative_for_translation_solution():
    dist = translation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        theta=0.1,
        lmax=10,
    )

    check = bordered_hessian_check(dist)

    assert check.is_minimum
    assert check.leading_minor_orders == tuple(range(3, 12))
    assert np.all(np.isfinite(check.leading_minors))
    assert np.all(np.array(check.leading_minors) < 0)


def test_bordered_hessian_is_symmetric_and_has_expected_block_form():
    dist = translation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        theta=0.1,
        lmax=8,
    )

    check = bordered_hessian_check(dist)
    matrix = check.matrix

    assert matrix.shape == (9, 9)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(matrix[0, 1:], dist.lengths)
    assert np.allclose(matrix[1:, 0], dist.lengths)


def test_free_energy_hessian_is_positive_on_constraint_tangent_space():
    dist = translation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        theta=0.1,
        lmax=10,
    )

    check = bordered_hessian_check(dist)

    assert np.all(np.isfinite(check.tangent_eigenvalues))
    assert np.all(np.array(check.tangent_eigenvalues) > 0)


def test_chapter4_hessian_check_applies_to_all_chapter3_isotropic_baselines():
    checks = hessian.compare_hessian_checks(chapter3_distributions())

    assert tuple(checks) == ("stack", "translation", "rotation")
    for check in checks.values():
        assert check.is_minimum
        assert check.leading_minor_orders == tuple(range(3, 12))
        assert np.all(np.isfinite(check.leading_minors))
        assert np.all(np.array(check.leading_minors) < 0)
        assert np.all(np.isfinite(check.tangent_eigenvalues))
        assert np.all(np.array(check.tangent_eigenvalues) > 0)
