from types import SimpleNamespace

from scripts import check_chapter5_wlc_exact_source_generator_transfer as checker


def _result(
    *,
    tube_closed: bool = True,
    source_rectangle: bool = True,
    response_promoted: bool = False,
):
    return checker.Chapter5WLCExactSourceGeneratorTransferResult(
        source=SimpleNamespace(
            source_cache_signature="a" * 64,
            source_maximum_degree=400,
            molecular_density=2.3,
            spectral_gap_lower=0.36,
        ),
        source_proof=SimpleNamespace(
            source_low_radius=0.001195,
            source_high_radius=0.001695,
            continuum_source_enclosed=source_rectangle,
        ),
        generator_tube=SimpleNamespace(
            closed=tube_closed,
            maximum_degree=12,
            maximum_source_degree=24,
            low_source_degrees=(2, 4, 6, 8),
            high_source_degrees=(10, 12, 14, 16, 18, 20, 22, 24),
            maximum_generator_absolute_error=8.6e-4,
            generator_error_row_sum_upper=0.0032,
            exact_stationary_source_to_retained_generator_transferred=(
                tube_closed
            ),
            continuum_high_response_tail_enclosed=False,
            continuum_coercivity=False,
        ),
        interval_response_atlas=SimpleNamespace(
            closed=False,
            exact_stationary_source_transferred=response_promoted,
            exact_continuum_gaunt_transferred=False,
            continuum_high_tail_enclosed=False,
            continuum_coercivity=False,
            maximum_interval_radius=1.7,
            maximum_generator_absolute_error=8.6e-4,
        ),
        interval_spectral_gap_lower=0.3568,
        trial_lower_ratio=0.2,
        failed_signed_orders=(-2, -1, 0, 1, 2),
    )


def test_checker_certifies_only_the_source_to_generator_transfer(capsys):
    code = checker.main([], result_evaluator=_result)
    output = capsys.readouterr().out

    assert code == 0
    assert "source_to_retained_generator_transferred=true" in output
    assert "direct_entrywise_interval_response_closed=false" in output
    assert (
        "exact_stationary_source_to_retained_response_transferred=false"
        in output
    )
    assert "continuum_coercivity=false" in output


def test_checker_fails_closed_without_the_continuum_source_rectangle(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(source_rectangle=False),
    )
    output = capsys.readouterr().out

    assert code == 1
    assert "first_failed_gate=continuum_stationary_source_rectangle" in output


def test_checker_rejects_an_unproved_response_promotion(capsys):
    code = checker.main(
        [],
        result_evaluator=lambda: _result(response_promoted=True),
    )
    output = capsys.readouterr().out

    assert code == 1
    assert "first_failed_gate=claim_boundary" in output
