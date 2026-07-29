from types import SimpleNamespace

from scripts import check_chapter5_wlc_correlated_source_response as checker


def _result(
    *,
    block_closed: bool = True,
    promote_continuum: bool = False,
    omit_last_block: bool = False,
    retained_lower: float = 0.377,
    source_degrees=checker.CHAPTER5_CORRELATED_SOURCE_DEGREES,
):
    signed_orders = tuple(range(-12, 13))
    if omit_last_block:
        signed_orders = signed_orders[:-1]
    blocks = tuple(
        SimpleNamespace(
            signed_order=signed_order,
            closed=block_closed,
            low_source_tensor_norm_upper=18.9,
            high_source_tensor_norm_upper=0.12,
            response_variation_upper_bound=0.023,
            transferred_separation_lower_bound=0.377,
            continuum_high_tail_enclosed=promote_continuum,
            continuum_coercivity=promote_continuum,
        )
        for signed_order in signed_orders
    )
    return checker.Chapter5WLCCorrelatedSourceResponseResult(
        source_transfer=SimpleNamespace(
            generator_tube=SimpleNamespace(closed=True),
            source_proof=SimpleNamespace(continuum_source_enclosed=True),
        ),
        exact_source_directions_by_block=tuple(
            SimpleNamespace(
                closed=True,
                target_maximum_degree=12,
                source_degrees=source_degrees,
                precision_bits=128,
                input_ulps=1,
            )
            for _ in signed_orders
        ),
        mixed_tensors_by_block=tuple(
            tuple(
                SimpleNamespace(closed=True)
                for _ in checker.CHAPTER5_CORRELATED_SOURCE_DEGREES
            )
            for _ in signed_orders
        ),
        block_certificates=blocks,
        retained_separation_lower_bound=retained_lower,
    )


def test_checker_certifies_retained_response_but_not_continuum(capsys):
    code = checker.main([], result_evaluator=_result)
    output = capsys.readouterr().out

    assert code == 0
    assert "retained_correlated_source_response_transferred=true" in output
    assert "retained_goldstone_leading_mode_identified=false" in output
    assert "continuum_high_tail_enclosed=false" in output
    assert "continuum_goldstone_quotient=false" in output
    assert "continuum_coercivity=false" in output


def test_checker_fails_closed_if_one_retained_block_is_open(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(block_closed=False),
    )
    output = capsys.readouterr().out

    assert code == 1
    assert "first_failed_gate=retained_response_transfer" in output


def test_checker_rejects_a_continuum_promotion(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(promote_continuum=True),
    )
    output = capsys.readouterr().out

    assert code == 1
    assert "first_failed_gate=claim_boundary" in output


def test_checker_fails_closed_if_one_signed_order_is_missing(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(omit_last_block=True),
    )
    output = capsys.readouterr().out

    assert code == 1
    assert "first_failed_gate=mixed_source_tensors" in output


def test_checker_fails_closed_if_reported_lower_bound_is_inflated(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(retained_lower=0.378),
    )
    output = capsys.readouterr().out

    assert code == 1
    assert "first_failed_gate=retained_response_transfer" in output


def test_checker_fails_closed_if_exact_source_support_is_incomplete(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(source_degrees=(2, 4, 6, 8)),
    )
    output = capsys.readouterr().out

    assert code == 1
    assert "first_failed_gate=mixed_source_tensors" in output
