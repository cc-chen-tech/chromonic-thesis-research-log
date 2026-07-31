import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_mass_multiplier_gradient import (
    evaluate_chapter5_wlc_axisymmetric_mass_multiplier_spectrum,
    evaluate_chapter5_wlc_finite_mass_multiplier_gradient,
)


def test_one_state_gradient_reduces_to_the_exact_scalar_identity():
    result = evaluate_chapter5_wlc_finite_mass_multiplier_gradient(
        generator=np.asarray([[-0.3]]),
        lambda_effective=0.8,
        gaunt_matrices=(np.asarray([[2.5]]),),
        interaction_weights=(0.04,),
    )

    assert result.closed
    assert result.mass_susceptibility > 0.0
    assert result.multiplier_gradient == pytest.approx((-0.5,))


def test_p20_gradient_matches_the_full_finite_coexistence_regression():
    center = np.asarray(
        [
            1.9715789006159528,
            2.3655134575319896,
            -0.6637579295445922,
            -0.05288006094323031,
            -0.007450535404823409,
            -0.00115576851520927,
            -0.0001783751591893984,
            -2.6542134235240752e-05,
            -3.7817772448405646e-06,
            -5.177732112989061e-07,
            -6.862313706822265e-08,
            -8.866819505954499e-09,
            1.3167241623616368,
        ]
    )
    density = float(center[1])
    basis = even_legendre_wlc_basis(20, 64)
    diffusion = -basis.degrees * (basis.degrees + 1.0) / 20.0
    generator = np.diag(diffusion) - np.einsum(
        "k,kij->ij",
        center[2:12],
        basis.gaunt_tensors[1:],
        optimize=True,
    )
    weights = -2.0 * density * basis.onsager_eigenvalues[1:]

    result = evaluate_chapter5_wlc_finite_mass_multiplier_gradient(
        generator=generator,
        lambda_effective=float(center[-1]),
        gaunt_matrices=tuple(basis.gaunt_tensors[1:]),
        interaction_weights=tuple(weights),
    )

    assert result.closed
    assert result.multiplier_gradient[:4] == pytest.approx(
        (
            -1.0941127003503546,
            -0.2696938498503971,
            -0.07282899943821157,
            -0.017976170694247805,
        ),
        rel=2e-11,
        abs=2e-12,
    )
    assert result.low_gradient_norm == pytest.approx(
        1.12935582506,
        rel=2e-10,
    )
    assert result.high_gradient_norm == pytest.approx(
        0.00405162466,
        rel=2e-9,
    )

    spectrum = evaluate_chapter5_wlc_axisymmetric_mass_multiplier_spectrum(
        generator=generator,
        lambda_effective=float(center[-1]),
        molecular_density=density,
        maximum_degree=20,
        low_mode_count=4,
    )
    assert spectrum.closed
    assert spectrum.degrees == tuple(range(2, 22, 2))
    assert spectrum.multiplier_gradient == pytest.approx(
        result.multiplier_gradient,
        rel=3e-12,
        abs=3e-13,
    )


@pytest.mark.parametrize(
    ("replacement", "match"),
    (
        ({"interaction_weights": (0.0,)}, "positive"),
        ({"gaunt_matrices": ()}, "same nonzero length"),
        ({"lambda_effective": -1.0}, "normalizable"),
    ),
)
def test_invalid_mass_gradient_inputs_fail_closed(replacement, match):
    arguments = {
        "generator": np.asarray([[-0.3]]),
        "lambda_effective": 0.8,
        "gaunt_matrices": (np.asarray([[1.0]]),),
        "interaction_weights": (0.04,),
    }
    arguments.update(replacement)
    with pytest.raises(ValueError, match=match):
        evaluate_chapter5_wlc_finite_mass_multiplier_gradient(**arguments)
