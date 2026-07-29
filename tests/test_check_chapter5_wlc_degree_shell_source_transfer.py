from dataclasses import replace

from chromonic.chapter5_wlc_degree_resolved_tail import (
    Chapter5WLCSignedOrderResponse,
    assemble_chapter5_wlc_degree_shell_response,
)
from chromonic.chapter5_wlc_degree_shell_source_transfer import (
    apply_chapter5_wlc_degree_shell_source_transfer,
    certify_chapter5_wlc_degree_shell_source_transfer,
)
from scripts import (
    check_chapter5_wlc_degree_shell_source_transfer as checker,
)


def _center_shell(degree: int):
    responses = tuple(
        Chapter5WLCSignedOrderResponse(
            signed_order=order,
            diagonal_response_lower=0.009,
            diagonal_response_upper=0.01,
            interval_radius=0.0005,
            response_ball_closed=True,
            source_signature="a" * 64,
            evaluator_signature="b" * 64,
        )
        for order in range(-degree, degree + 1)
    )
    return assemble_chapter5_wlc_degree_shell_response(
        shell_degree=degree,
        requested_maximum_degree=16,
        represented_maximum_degree=16,
        polar_quadrature_order=40,
        azimuthal_quadrature_order=120,
        precision_bits=128,
        signed_order_responses=responses,
    )


def _transfer(degree: int):
    center = _center_shell(degree)
    rectangle = tuple(
        Chapter5WLCSignedOrderResponse(
            signed_order=order,
            diagonal_response_lower=0.008,
            diagonal_response_upper=0.012,
            interval_radius=0.002,
            response_ball_closed=True,
            source_signature="a" * 64,
            evaluator_signature="c" * 64,
        )
        for order in range(-degree, degree + 1)
    )
    transfer = certify_chapter5_wlc_degree_shell_source_transfer(
        center_shell=center,
        rectangle_signed_order_responses=rectangle,
        low_energy_radius=0.001195,
        high_energy_radius=0.001695,
        source_rectangle_certified=True,
        exact_gaunt_transferred=True,
        exact_source_generator_tube_transferred=True,
        generator_tube_signature="d" * 64,
    )
    return transfer, apply_chapter5_wlc_degree_shell_source_transfer(
        center,
        transfer,
    )


def _result(
    *,
    shell_degrees=(14, 16),
    transfers=None,
    continuum_coercivity: bool = False,
):
    if transfers is None:
        transfer14, shell14 = _transfer(14)
        transfer16, shell16 = _transfer(16)
        transfers = (transfer14, transfer16)
        shells = (shell14, shell16)
    else:
        shells = tuple(
            apply_chapter5_wlc_degree_shell_source_transfer(
                transfer.center_shell,
                transfer,
            )
            for transfer in transfers
        )
    return checker.Chapter5WLCDegreeShellSourceTransferResult(
        maximum_degree=16,
        shell_degrees=shell_degrees,
        source_signature="a" * 64,
        source_low_radius=0.001195,
        source_high_radius=0.001695,
        generator_tube_signature="d" * 64,
        center_shells=tuple(
            transfer.center_shell for transfer in transfers
        ),
        source_transfers=transfers,
        transferred_shells=shells,
        finite_source_closed=True,
        exact_gaunt_transferred=True,
        source_rectangle_certified=True,
        source_generator_tube_transferred=True,
        every_interval_response_block_closed=True,
        source_rectangle_transferred=True,
        remote_tail_enclosed=False,
        continuum_goldstone_quotient=False,
        continuum_coercivity=continuum_coercivity,
        status="chapter5_wlc_degree_shell_source_transfer_closed",
    )


def test_checker_reports_source_transferred_shells_without_remote_promotion(
    capsys,
):
    assert checker.main(
        ["--maximum-degree", "16"],
        result_evaluator=lambda maximum_degree: _result(),
    ) == 0

    output = capsys.readouterr().out
    assert "shell_degree=14" in output
    assert "shell_degree=16" in output
    assert "source_rectangle_transferred=true" in output
    assert "remote_tail_enclosed=false" in output
    assert "continuum_goldstone_quotient=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed: degree shells transferred over source rectangle" in output


def test_checker_rejects_duplicate_shell_transfer(capsys):
    transfer, _ = _transfer(14)
    result = _result(
        shell_degrees=(14, 14),
        transfers=(transfer, transfer),
    )
    assert checker.main(
        ["--maximum-degree", "16"],
        result_evaluator=lambda maximum_degree: result,
    ) == 1

    assert "first_failed_gate=source_transfer_inventory" in capsys.readouterr().out


def test_checker_rejects_continuum_promotion(capsys):
    result = _result(continuum_coercivity=True)
    assert checker.main(
        ["--maximum-degree", "16"],
        result_evaluator=lambda maximum_degree: result,
    ) == 1

    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out


def test_checker_rejects_tampered_transfer_evidence(capsys):
    transfer14, _ = _transfer(14)
    transfer16, _ = _transfer(16)
    tampered = replace(
        transfer14,
        rectangle_trace_upper=0.5 * transfer14.rectangle_trace_upper,
    )
    result = replace(
        _result(transfers=(transfer14, transfer16)),
        source_transfers=(tampered, transfer16),
    )
    assert checker.main(
        ["--maximum-degree", "16"],
        result_evaluator=lambda maximum_degree: result,
    ) == 1

    assert "first_failed_gate=source_transfer_inventory" in capsys.readouterr().out


def test_checker_rejects_cutoff_mismatch(capsys):
    assert checker.main(
        ["--maximum-degree", "14"],
        result_evaluator=lambda maximum_degree: _result(),
    ) == 1

    assert "first_failed_gate=source_transfer_inventory" in capsys.readouterr().out
