import numpy as np
import pytest

from chromonic.chapter5_wlc_arb_quotient import (
    evaluate_chapter5_wlc_arb_finite_quotient,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is an optional rigorous dependency",
)


def test_arb_ldlt_certifies_a_strict_binary64_quotient_lower_bound():
    matrix = np.array([[0.42, 0.03], [0.03, 1.10]], dtype=float)

    certificate = evaluate_chapter5_wlc_arb_finite_quotient(
        matrix,
        trial_lower_bound=0.40,
        precision_bits=128,
        input_ulps=1,
    )

    assert certificate.dimension == 2
    assert certificate.binary64_entries_enclosed
    assert certificate.shifted_ldlt_positive
    assert certificate.binary64_quotient_lower_bound_certified
    assert certificate.certified_lower_bound == pytest.approx(0.40)
    assert certificate.minimum_pivot_lower_bound > 0.0
    assert not certificate.upstream_finite_operator_enclosed
    assert not certificate.continuum_source_enclosed
    assert not certificate.continuum_goldstone_quotient_enclosed
    assert not certificate.continuum_coercivity
    assert certificate.status == "arb_binary64_quotient_lower_bound_certified"


def test_arb_ldlt_fails_closed_above_the_matrix_minimum():
    matrix = np.array([[0.42, 0.03], [0.03, 1.10]], dtype=float)

    certificate = evaluate_chapter5_wlc_arb_finite_quotient(
        matrix,
        trial_lower_bound=0.43,
        precision_bits=128,
        input_ulps=1,
    )

    assert not certificate.shifted_ldlt_positive
    assert not certificate.binary64_quotient_lower_bound_certified
    assert certificate.first_failed_pivot == 0
    assert certificate.status == "arb_binary64_quotient_lower_bound_not_certified"


def test_arb_quotient_requires_an_exactly_symmetric_finite_matrix():
    with pytest.raises(ValueError, match="exactly symmetric"):
        evaluate_chapter5_wlc_arb_finite_quotient(
            np.array([[1.0, 0.1], [0.2, 1.0]]),
            trial_lower_bound=0.5,
        )


@pytest.mark.parametrize(
    ("name", "value", "error"),
    (
        ("trial_lower_bound", True, TypeError),
        ("precision_bits", 32, ValueError),
        ("input_ulps", 0, ValueError),
    ),
)
def test_arb_quotient_rejects_invalid_controls(name, value, error):
    arguments = dict(
        matrix=np.eye(2),
        trial_lower_bound=0.5,
        precision_bits=128,
        input_ulps=1,
    )
    arguments[name] = value
    with pytest.raises(error):
        evaluate_chapter5_wlc_arb_finite_quotient(**arguments)
