from dataclasses import replace
import gzip
import hashlib
import json

import numpy as np
import pytest

from scripts import (
    check_chapter6_wlc_l60_l200_low_tensor_transport as transport_checker,
)
from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_wlc_l60_l200_low_tensor_transport import (
    evaluate_chapter6_wlc_low_tensor_transport_assessment,
    evaluate_chapter6_wlc_low_direction_block_envelope,
    evaluate_chapter6_wlc_l60_l200_source_identity,
)


def _frozen_transport_record(bounds, *, run_fingerprint="current-run"):
    return {
        "certificate_id": (
            transport_checker.CHAPTER6_TRANSPORT_COVER_CERTIFICATE_ID
        ),
        "run_fingerprint": run_fingerprint,
        "checkpoint_schema_version": (
            transport_checker.CHAPTER6_TRANSPORT_COVER_SCHEMA_VERSION
        ),
        "source_certificate_id": (
            transport_checker.CHAPTER6_TRANSPORT_COVER_SOURCE_CERTIFICATE_ID
        ),
        "source_compressed_sha256": "source-compressed",
        "source_uncompressed_sha256": "source-uncompressed",
        "precision_bits": (
            transport_checker.cover_checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        ),
        "leaf_id": "leaf",
        "depth": 0,
        "bounds": bounds,
        "bounds_key": transport_checker.cover_checker._bounds_key(bounds),
        "ok": True,
        "error": "",
        "high_degrees": [16, 18],
        "gaunt_selection_limit": 18,
        "normalized_c3_upper": 1.0,
        "normalized_c3_target": 10.0,
        "normalized_c4_upper": 2.0,
        "normalized_c4_target": 20.0,
        "spectral_gap_lower": 0.17,
        "fixed_mass_spectral_gap_lower": 0.16,
        "mass_susceptibility_lower": 1.5,
        "generator_displacement_upper": 0.03,
        "lambda_displacement_upper": 0.01,
        "c4_multiplier_coefficient_uppers": [0.1, 0.2, 0.3, 0.4],
        "gaunt_selection_tail_zero": True,
        "p2468_base_cell_enclosed": True,
        "fixed_mass_c3_path_enclosed": True,
        "every_marked_low_response_enclosed": True,
        "fixed_mass_c4_path_enclosed": True,
        "finite_all_degree_c34_cell_enclosed": True,
    }


def test_transport_cover_replay_validates_full_metadata_and_exact_key(tmp_path):
    bounds = ((-1.0, 0.0),) * 4
    record = _frozen_transport_record(bounds)
    artifact = tmp_path / "transport-cover.jsonl.gz"
    with gzip.open(artifact, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    compressed = artifact.read_bytes()
    uncompressed = gzip.decompress(compressed)

    replay = transport_checker._load_transport_cover_replay(
        artifact,
        expected_compressed_sha256=hashlib.sha256(compressed).hexdigest(),
        expected_uncompressed_sha256=hashlib.sha256(uncompressed).hexdigest(),
        expected_run_fingerprint="current-run",
        expected_source_compressed_sha256="source-compressed",
        expected_source_uncompressed_sha256="source-uncompressed",
        source_tasks=(("leaf", 0, bounds),),
        high_degrees=(16, 18),
        gaunt_selection_limit=18,
        c3_target=10.0,
        c4_target=20.0,
    )

    assert replay.replayed_leaf_count == 1
    assert replay.provenance_verified
    assert replay.exact_source_keys
    assert replay.run_fingerprint_verified
    assert replay.schema_version_verified
    assert replay.precision_bits_verified
    assert replay.minimum_spectral_gap_lower == 0.17
    assert replay.maximum_generator_displacement_upper == 0.03
    assert artifact.read_bytes() == compressed


def test_transport_cover_replay_rejects_missing_current_metadata(tmp_path):
    bounds = ((-1.0, 0.0),) * 4
    record = _frozen_transport_record(bounds)
    record.pop("run_fingerprint")
    artifact = tmp_path / "transport-cover.jsonl.gz"
    with gzip.open(artifact, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    compressed = artifact.read_bytes()
    uncompressed = gzip.decompress(compressed)

    with pytest.raises(RuntimeError, match="metadata"):
        transport_checker._load_transport_cover_replay(
            artifact,
            expected_compressed_sha256=hashlib.sha256(compressed).hexdigest(),
            expected_uncompressed_sha256=(
                hashlib.sha256(uncompressed).hexdigest()
            ),
            expected_run_fingerprint="current-run",
            expected_source_compressed_sha256="source-compressed",
            expected_source_uncompressed_sha256="source-uncompressed",
            source_tasks=(("leaf", 0, bounds),),
            high_degrees=(16, 18),
            gaunt_selection_limit=18,
            c3_target=10.0,
            c4_target=20.0,
        )


def test_transport_cover_migration_is_deterministic_and_complete(tmp_path):
    bounds = ((-1.0, 0.0),) * 4
    legacy = _frozen_transport_record(bounds)
    legacy["certificate_id"] = (
        transport_checker.CHAPTER6_TRANSPORT_COVER_SOURCE_CERTIFICATE_ID
    )
    for field in (
        "run_fingerprint",
        "checkpoint_schema_version",
        "precision_bits",
        "source_certificate_id",
        "source_compressed_sha256",
        "source_uncompressed_sha256",
    ):
        legacy.pop(field)
    source = tmp_path / "legacy.jsonl.gz"
    with gzip.open(source, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(legacy) + "\n")
    source_compressed = source.read_bytes()
    source_uncompressed = gzip.decompress(source_compressed)
    arguments = {
        "source_path": source,
        "expected_source_compressed_sha256": hashlib.sha256(
            source_compressed
        ).hexdigest(),
        "expected_source_uncompressed_sha256": hashlib.sha256(
            source_uncompressed
        ).hexdigest(),
        "run_fingerprint": "current-run",
        "source_tasks": (("leaf", 0, bounds),),
        "high_degrees": (16, 18),
        "gaunt_selection_limit": 18,
        "c3_target": 10.0,
        "c4_target": 20.0,
    }

    first = transport_checker._build_transport_cover_replay_payload(**arguments)
    second = transport_checker._build_transport_cover_replay_payload(**arguments)

    assert first == second
    records = [
        json.loads(line)
        for line in gzip.decompress(first).decode("utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["run_fingerprint"] == "current-run"
    assert records[0]["checkpoint_schema_version"] == 1
    assert records[0]["precision_bits"] == (
        transport_checker.cover_checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
    )
    assert records[0]["source_compressed_sha256"] == hashlib.sha256(
        source_compressed
    ).hexdigest()


def _identity(**overrides):
    values = {
        "low_maximum_degree": 60,
        "high_maximum_degree": 200,
        "low_molecular_density": 2.745984325468291,
        "high_molecular_density": 2.745984325468291,
        "low_lambda_effective": 1.8949782222625713,
        "high_lambda_effective": 1.8949782222625713,
        "low_field_coefficients": np.linspace(-0.4, 0.2, 30),
        "high_field_coefficients": np.concatenate(
            (np.linspace(-0.4, 0.2, 30), np.zeros(70))
        ),
    }
    values.update(overrides)
    return evaluate_chapter6_wlc_l60_l200_source_identity(**values)


def test_l60_l200_source_identity_closes_only_for_the_same_p60_source():
    result = _identity()

    assert result.closed
    assert result.low_maximum_degree == 60
    assert result.high_maximum_degree == 200
    assert result.density_absolute_difference == 0.0
    assert result.lambda_absolute_difference == 0.0
    assert result.low_field_max_absolute_difference == 0.0
    assert result.high_field_tail_l2_norm == 0.0
    assert result.same_projected_source
    assert result.zero_high_field_tail
    assert result.angular_galerkin_transport_only
    assert not result.nonzero_high_base_transport
    assert not result.continuum_source
    assert not result.continuum_coercivity
    assert not result.full_sphere
    assert not result.low_field_coefficients.flags.writeable
    assert not result.high_field_coefficients.flags.writeable


@pytest.mark.parametrize(
    ("name", "overrides"),
    (
        (
            "density",
            {"high_molecular_density": 2.745984325468292},
        ),
        (
            "lambda",
            {"high_lambda_effective": 1.894978222262572},
        ),
        (
            "low_field",
            {
                "high_field_coefficients": np.concatenate(
                    (np.linspace(-0.4, 0.2, 30) + 1e-15, np.zeros(70))
                )
            },
        ),
        (
            "high_tail",
            {
                "high_field_coefficients": np.concatenate(
                    (np.linspace(-0.4, 0.2, 30), np.array([1e-30]), np.zeros(69))
                )
            },
        ),
    ),
)
def test_l60_l200_source_identity_fails_closed_on_any_source_change(
    name,
    overrides,
):
    result = _identity(**overrides)

    assert not result.closed, name
    assert result.status == "chapter6_wlc_l60_l200_source_identity_open"
    assert not result.angular_galerkin_transport_only


def test_l60_l200_source_identity_rejects_wrong_dimensions_and_nonfinite_data():
    with pytest.raises(ValueError, match="low_field_coefficients"):
        _identity(low_field_coefficients=np.zeros(29))
    with pytest.raises(ValueError, match="high_field_coefficients"):
        _identity(high_field_coefficients=np.zeros(99))
    with pytest.raises(ValueError, match="finite"):
        _identity(high_molecular_density=np.inf)
    with pytest.raises(ValueError, match="even integer"):
        _identity(high_maximum_degree=199)


def test_l60_l200_source_identity_claim_promotions_do_not_close():
    result = _identity()

    assert not replace(result, continuum_source=True).closed
    assert not replace(result, continuum_coercivity=True).closed
    assert not replace(result, full_sphere=True).closed
    assert not replace(result, nonzero_high_base_transport=True).closed


def _synthetic_direction_envelope():
    basis = even_legendre_wlc_basis(40, 512)
    matrices = tuple(basis.gaunt_tensors[index] for index in (1, 2, 3, 4))
    return evaluate_chapter6_wlc_low_direction_block_envelope(
        gaunt_matrices=matrices,
        interaction_weights=(1.2, 0.7, 0.3, 0.1),
        direction_degrees=(2, 4, 6, 8),
        basis_degrees=basis.degrees,
        block_slices=(slice(0, 5), slice(5, 11), slice(11, 21)),
    ), matrices


def test_low_direction_block_envelope_contains_sampled_unit_directions():
    result, matrices = _synthetic_direction_envelope()
    rng = np.random.default_rng(731)
    blocks = (slice(0, 5), slice(5, 11), slice(11, 21))

    assert result.closed
    assert result.block_operator_norm_upper.shape == (3, 3)
    assert result.block_operator_norm_upper[0, 2] == 0.0
    for _ in range(100):
        direction = rng.normal(size=4)
        direction /= np.linalg.norm(direction)
        combined = sum(
            -coordinate * np.sqrt(weight) * matrix
            for coordinate, weight, matrix in zip(
                direction,
                (1.2, 0.7, 0.3, 0.1),
                matrices,
            )
        )
        for row, left in enumerate(blocks):
            for column, right in enumerate(blocks):
                if {row, column} == {0, 2}:
                    assert np.linalg.norm(
                        combined[left, right],
                        ord=2,
                    ) < 1e-10
                    continue
                assert np.linalg.norm(
                    combined[left, right],
                    ord=2,
                ) <= result.block_operator_norm_upper[row, column]


def test_low_direction_tail_diagonal_uses_legendre_supremum():
    result, _ = _synthetic_direction_envelope()
    expected = np.sqrt(
        sum(
            weight * (2 * degree + 1)
            for weight, degree in zip(
                (1.2, 0.7, 0.3, 0.1),
                (2, 4, 6, 8),
            )
        )
    )

    assert result.direction_supremum_upper >= expected
    assert result.block_operator_norm_upper[2, 2] == (
        result.direction_supremum_upper
    )
    assert np.all(
        result.block_operator_norm_upper
        <= result.direction_supremum_upper
    )


def test_low_direction_block_envelope_rejects_invalid_structure():
    _, matrices = _synthetic_direction_envelope()
    with pytest.raises(ValueError, match="positive"):
        evaluate_chapter6_wlc_low_direction_block_envelope(
            gaunt_matrices=matrices,
            interaction_weights=(1.2, 0.7, 0.3, 0.0),
            direction_degrees=(2, 4, 6, 8),
            basis_degrees=np.arange(0, 42, 2),
            block_slices=(slice(0, 5), slice(5, 11), slice(11, 21)),
        )
    with pytest.raises(ValueError, match="contiguous"):
        evaluate_chapter6_wlc_low_direction_block_envelope(
            gaunt_matrices=matrices,
            interaction_weights=(1.2, 0.7, 0.3, 0.1),
            direction_degrees=(2, 4, 6, 8),
            basis_degrees=np.arange(0, 42, 2),
            block_slices=(slice(0, 4), slice(5, 11), slice(11, 21)),
        )


def test_low_tensor_transport_assessment_closes_only_the_conditional_budget():
    identity = _identity()
    result = evaluate_chapter6_wlc_low_tensor_transport_assessment(
        source_identity=identity,
        localized_uniform_low_response_bound=0.7009190328540912,
        maximum_permitted_low_response_bound=0.8652202917242109,
        localized_schur_correction_bound=0.004088161841708815,
        working_energy_radius=0.0045,
        generic_marked_c2_upper=33.972,
        localized_box_enclosed=True,
        symmetric_ball_enclosed=False,
        symmetric_ball_first_failed_gate="susceptibility_positive",
    )

    assert result.audited
    assert result.preselected_box_response_certified
    assert result.conditional_scalar_schur_budget_verified
    assert not result.componentwise_correction_localized
    assert not result.localized_transport_certified
    assert not result.generic_marked_budget_verified
    assert not result.symmetric_ball_enclosed
    assert not result.finite_angular_transport_certified
    assert not result.uniform_l200_low_block
    assert not result.nonzero_high_base_transport
    assert not result.nonzero_p10_base
    assert not result.nonzero_p12_plus_base
    assert not result.continuum_source
    assert not result.continuum_coercivity
    assert not result.full_sphere
    assert result.status == "preselected_box_conditional_schur_only"


def test_low_tensor_transport_assessment_rejects_false_global_promotion():
    result = evaluate_chapter6_wlc_low_tensor_transport_assessment(
        source_identity=_identity(),
        localized_uniform_low_response_bound=0.46,
        maximum_permitted_low_response_bound=0.86,
        localized_schur_correction_bound=0.004,
        working_energy_radius=0.0045,
        generic_marked_c2_upper=34.0,
        localized_box_enclosed=True,
        symmetric_ball_enclosed=False,
        symmetric_ball_first_failed_gate="susceptibility_positive",
    )

    assert not replace(result, uniform_l200_low_block=True).audited
    assert not replace(
        result,
        finite_angular_transport_certified=True,
    ).audited
    assert not replace(result, componentwise_correction_localized=True).audited
    assert not replace(result, nonzero_p10_base=True).audited
    assert not replace(result, nonzero_p12_plus_base=True).audited
    assert not replace(result, continuum_source=True).audited


def test_low_tensor_transport_assessment_requires_an_explicit_global_failure():
    with pytest.raises(ValueError, match="first_failed_gate"):
        evaluate_chapter6_wlc_low_tensor_transport_assessment(
            source_identity=_identity(),
            localized_uniform_low_response_bound=0.46,
            maximum_permitted_low_response_bound=0.86,
            localized_schur_correction_bound=0.004,
            working_energy_radius=0.0045,
            generic_marked_c2_upper=34.0,
            localized_box_enclosed=True,
            symmetric_ball_enclosed=False,
            symmetric_ball_first_failed_gate="",
        )


def test_low_tensor_transport_checker_smoke_is_structure_only(capsys):
    assert transport_checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "authoritative_source_evaluated=0" in output
    assert "preselected_box_response_certified=0" in output
    assert "conditional_scalar_schur_budget_verified=0" in output
    assert "componentwise_correction_localized=0" in output
    assert "localized_transport_certified=0" in output
    assert "symmetric_ball_enclosed=0" in output
    assert "finite_angular_transport_certified=0" in output
    assert "uniform_l200_low_block=0" in output
    assert "nonzero_p10_base=0" in output
    assert "nonzero_p12_plus_base=0" in output
    assert "continuum_source=0" in output
    assert "check=passed: smoke structure only; no certificate evaluated" in output


def test_low_tensor_transport_checker_rejects_claim_promotion():
    row = transport_checker._evaluate_smoke_row()

    assert transport_checker._failed_gate(row, expected_full=False) is None
    promoted = replace(
        row,
        assessment=replace(
            row.assessment,
            uniform_l200_low_block=True,
        ),
    )
    assert (
        transport_checker._failed_gate(promoted, expected_full=False)
        == "smoke_boundary"
    )
