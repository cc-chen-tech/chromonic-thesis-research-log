from pathlib import Path

import pytest


def test_load_aggregate_length_observables_csv(tmp_path: Path):
    from chromonic.observables import load_aggregate_length_observables_csv

    csv_path = tmp_path / "length_targets.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,method,phase,average_length,uncertainty,source,notes",
                "short,DSCG,SAXS,nematic,3.0,0.2,scenario,short aggregate target",
                "long,DSCG,NMR,nematic,3.9,,scenario,long aggregate target",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_aggregate_length_observables_csv(csv_path)

    assert [row.label for row in rows] == ["short", "long"]
    assert rows[0].average_length == 3.0
    assert rows[0].uncertainty == 0.2
    assert rows[1].uncertainty is None
    assert rows[1].notes == "long aggregate target"


def test_load_aggregate_length_observables_csv_requires_positive_lengths(tmp_path: Path):
    from chromonic.observables import load_aggregate_length_observables_csv

    csv_path = tmp_path / "length_targets.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,method,phase,average_length,uncertainty,source,notes",
                "bad,DSCG,SAXS,nematic,0.0,0.1,scenario,invalid",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="average_length"):
        load_aggregate_length_observables_csv(csv_path)


def test_aggregate_length_observable_target_tolerance_prefers_uncertainty():
    from chromonic.observables import AggregateLengthObservable

    with_uncertainty = AggregateLengthObservable(
        label="measured",
        system="DSCG",
        method="SAXS",
        phase="nematic",
        average_length=3.5,
        uncertainty=0.25,
        source="paper",
        notes="",
    )
    without_uncertainty = AggregateLengthObservable(
        label="scenario",
        system="DSCG",
        method="scenario",
        phase="nematic",
        average_length=3.5,
        uncertainty=None,
        source="scenario",
        notes="",
    )

    assert with_uncertainty.target_tolerance(default=0.5) == 0.25
    assert without_uncertainty.target_tolerance(default=0.5) == 0.5


def test_load_length_observable_source_candidates_csv(tmp_path: Path):
    from chromonic.observables import load_length_observable_source_candidates_csv

    csv_path = tmp_path / "candidate_sources.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,method,observable_kind,extraction_status,source_url,notes",
                "dscg_d2o,DSCG,SAXS,correlation_length,not_direct_average_length,https://arxiv.org/abs/2409.05097,X-ray candidate",
                "cg_model,chromonic,CG,aggregate_distribution,extractable_from_simulation,https://example.test,simulation candidate",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_length_observable_source_candidates_csv(csv_path)

    assert [row.label for row in rows] == ["dscg_d2o", "cg_model"]
    assert rows[0].is_direct_average_length is False
    assert rows[1].observable_kind == "aggregate_distribution"


def test_length_observable_source_candidate_rejects_empty_status():
    from chromonic.observables import LengthObservableSourceCandidate

    with pytest.raises(ValueError, match="extraction_status"):
        LengthObservableSourceCandidate(
            label="bad",
            system="DSCG",
            method="SAXS",
            observable_kind="correlation_length",
            extraction_status="",
            source_url="https://example.test",
            notes="",
        )


def test_load_length_observable_extraction_tasks_csv(tmp_path: Path):
    from chromonic.observables import load_length_observable_extraction_tasks_csv

    csv_path = tmp_path / "extraction_tasks.csv"
    csv_path.write_text(
        "\n".join(
            [
                "task_id,source_label,task_type,status,target_observable,expected_artifact,next_action,notes",
                "task-1,dscg_d2o_2024,figure_digitization,pending,average_length,derived csv,Digitize SAXS figure,requires figure coordinates",
                "task-2,soft_matter_2020_cg,simulation_generation,ready,aggregate_distribution,trajectory summary,Run CG simulation,requires model setup",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tasks = load_length_observable_extraction_tasks_csv(csv_path)

    assert [task.task_id for task in tasks] == ["task-1", "task-2"]
    assert tasks[0].is_numeric_target_ready is False
    assert tasks[1].status == "ready"
    assert tasks[1].target_observable == "aggregate_distribution"


def test_length_observable_extraction_task_validates_status():
    from chromonic.observables import LengthObservableExtractionTask

    with pytest.raises(ValueError, match="status"):
        LengthObservableExtractionTask(
            task_id="bad",
            source_label="dscg_d2o_2024",
            task_type="figure_digitization",
            status="",
            target_observable="average_length",
            expected_artifact="derived csv",
            next_action="Digitize figure",
            notes="",
        )


def test_audit_length_observable_pipeline_counts_sources_and_tasks():
    from chromonic.observables import (
        LengthObservableExtractionTask,
        LengthObservableSourceCandidate,
        audit_length_observable_pipeline,
    )

    sources = [
        LengthObservableSourceCandidate(
            label="dscg_d2o_2024",
            system="DSCG",
            method="SAXS/NMR",
            observable_kind="correlation_length",
            extraction_status="not_direct_average_length",
            source_url="https://arxiv.org/abs/2409.05097",
            notes="",
        ),
        LengthObservableSourceCandidate(
            label="soft_matter_2020_cg",
            system="chromonic",
            method="CG",
            observable_kind="aggregate_distribution",
            extraction_status="extractable_from_simulation",
            source_url="https://example.test",
            notes="",
        ),
    ]
    tasks = [
        LengthObservableExtractionTask(
            task_id="extract-dscg",
            source_label="dscg_d2o_2024",
            task_type="figure_table_extraction",
            status="pending",
            target_observable="average_length_or_proxy",
            expected_artifact="derived csv",
            next_action="Inspect figures",
            notes="",
        ),
        LengthObservableExtractionTask(
            task_id="generate-cg",
            source_label="soft_matter_2020_cg",
            task_type="simulation_generation",
            status="numeric_target_ready",
            target_observable="aggregate_distribution",
            expected_artifact="simulated csv",
            next_action="Load target csv",
            notes="",
        ),
    ]

    audit = audit_length_observable_pipeline(sources, tasks)

    assert audit.source_count == 2
    assert audit.task_count == 2
    assert audit.numeric_ready_task_count == 1
    assert audit.pending_task_count == 1
    assert audit.sources_without_tasks == ()
    assert audit.tasks_without_sources == ()
    assert audit.has_orphans is False


def test_audit_length_observable_pipeline_reports_orphans():
    from chromonic.observables import (
        LengthObservableExtractionTask,
        LengthObservableSourceCandidate,
        audit_length_observable_pipeline,
    )

    sources = [
        LengthObservableSourceCandidate(
            label="registered_without_task",
            system="DSCG",
            method="SAXS",
            observable_kind="correlation_length",
            extraction_status="not_direct_average_length",
            source_url="https://example.test/source",
            notes="",
        )
    ]
    tasks = [
        LengthObservableExtractionTask(
            task_id="orphan-task",
            source_label="missing_source",
            task_type="model_mapping",
            status="pending",
            target_observable="length_trend",
            expected_artifact="note",
            next_action="Map variables",
            notes="",
        )
    ]

    audit = audit_length_observable_pipeline(sources, tasks)

    assert audit.sources_without_tasks == ("registered_without_task",)
    assert audit.tasks_without_sources == ("orphan-task",)
    assert audit.has_orphans is True


def test_load_simulated_aggregate_length_distribution_csv(tmp_path: Path):
    from chromonic.observables import load_simulated_aggregate_length_distribution_csv

    csv_path = tmp_path / "simulated_distribution.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,model,concentration_wt_percent,temperature_K,cluster_length,cluster_count,frame_start_ns,frame_end_ns,source,notes",
                "soft_matter_trial,TP6EO2M,MARTINI_N1a,26.1,300,2,4,100,500,reproduced trajectory,short stacks",
                "soft_matter_trial,TP6EO2M,MARTINI_N1a,26.1,300,10,1,100,500,reproduced trajectory,long stack",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_simulated_aggregate_length_distribution_csv(csv_path)

    assert [row.cluster_length for row in rows] == [2, 10]
    assert [row.cluster_count for row in rows] == [4, 1]
    assert rows[0].concentration_wt_percent == 26.1
    assert rows[0].temperature_K == 300.0
    assert rows[0].frame_start_ns == 100.0
    assert rows[0].frame_end_ns == 500.0
    assert rows[1].notes == "long stack"


def test_load_simulated_aggregate_length_distribution_csv_allows_header_only_schema(tmp_path: Path):
    from chromonic.observables import load_simulated_aggregate_length_distribution_csv

    csv_path = tmp_path / "simulated_distribution_schema.csv"
    csv_path.write_text(
        "label,system,model,concentration_wt_percent,temperature_K,cluster_length,"
        "cluster_count,frame_start_ns,frame_end_ns,source,notes\n",
        encoding="utf-8",
    )

    assert load_simulated_aggregate_length_distribution_csv(csv_path) == []


def test_simulated_aggregate_length_distribution_rejects_invalid_cluster_length(tmp_path: Path):
    from chromonic.observables import load_simulated_aggregate_length_distribution_csv

    csv_path = tmp_path / "bad_simulated_distribution.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,model,concentration_wt_percent,temperature_K,cluster_length,cluster_count,frame_start_ns,frame_end_ns,source,notes",
                "bad,TP6EO2M,MARTINI_N1a,26.1,300,0,1,100,500,reproduced trajectory,invalid",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="cluster_length"):
        load_simulated_aggregate_length_distribution_csv(csv_path)


def test_summarize_simulated_aggregate_length_distribution():
    from chromonic.observables import (
        SimulatedAggregateLengthDistribution,
        summarize_simulated_aggregate_length_distribution,
    )

    records = [
        SimulatedAggregateLengthDistribution(
            label="soft_matter_trial",
            system="TP6EO2M",
            model="MARTINI_N1a",
            concentration_wt_percent=26.1,
            temperature_K=300.0,
            cluster_length=2,
            cluster_count=4,
            frame_start_ns=100.0,
            frame_end_ns=500.0,
            source="fixture",
            notes="",
        ),
        SimulatedAggregateLengthDistribution(
            label="soft_matter_trial",
            system="TP6EO2M",
            model="MARTINI_N1a",
            concentration_wt_percent=26.1,
            temperature_K=300.0,
            cluster_length=10,
            cluster_count=1,
            frame_start_ns=100.0,
            frame_end_ns=500.0,
            source="fixture",
            notes="",
        ),
    ]

    summary = summarize_simulated_aggregate_length_distribution(records)

    assert summary.label == "soft_matter_trial"
    assert summary.system == "TP6EO2M"
    assert summary.model == "MARTINI_N1a"
    assert summary.total_clusters == 5
    assert summary.total_molecules == 18
    assert summary.weighted_average_length == 3.6
    assert summary.max_cluster_length == 10
    assert summary.frame_start_ns == 100.0
    assert summary.frame_end_ns == 500.0


def test_summarize_simulated_aggregate_length_distribution_rejects_empty_records():
    from chromonic.observables import summarize_simulated_aggregate_length_distribution

    with pytest.raises(ValueError, match="at least one"):
        summarize_simulated_aggregate_length_distribution([])


def test_summarize_simulated_aggregate_length_distribution_rejects_mixed_conditions():
    from chromonic.observables import (
        SimulatedAggregateLengthDistribution,
        summarize_simulated_aggregate_length_distribution,
    )

    records = [
        SimulatedAggregateLengthDistribution(
            label="condition_a",
            system="TP6EO2M",
            model="MARTINI_N1a",
            concentration_wt_percent=26.1,
            temperature_K=300.0,
            cluster_length=2,
            cluster_count=4,
            frame_start_ns=100.0,
            frame_end_ns=500.0,
            source="fixture",
            notes="",
        ),
        SimulatedAggregateLengthDistribution(
            label="condition_b",
            system="TP6EO2M",
            model="MARTINI_N1a",
            concentration_wt_percent=26.1,
            temperature_K=300.0,
            cluster_length=10,
            cluster_count=1,
            frame_start_ns=100.0,
            frame_end_ns=500.0,
            source="fixture",
            notes="",
        ),
    ]

    with pytest.raises(ValueError, match="same simulation condition"):
        summarize_simulated_aggregate_length_distribution(records)


def test_simulated_summary_to_observable_requires_numeric_ready_task():
    from chromonic.observables import (
        LengthObservableExtractionTask,
        SimulatedAggregateLengthSummary,
        simulated_summary_to_aggregate_length_observable,
    )

    summary = SimulatedAggregateLengthSummary(
        label="soft_matter_trial",
        system="TP6EO2M",
        model="MARTINI_N1a",
        concentration_wt_percent=26.1,
        temperature_K=300.0,
        total_clusters=5,
        total_molecules=18,
        weighted_average_length=3.6,
        max_cluster_length=10,
        frame_start_ns=100.0,
        frame_end_ns=500.0,
    )
    task = LengthObservableExtractionTask(
        task_id="generate-soft-matter-cg-distribution",
        source_label="soft_matter_2020_cg",
        task_type="simulation_generation",
        status="simulation_protocol_mapped_not_numeric",
        target_observable="aggregate_distribution",
        expected_artifact="data/observables/extraction_notes/soft_matter_2020_cg_distribution.md",
        next_action="Reproduce trajectories",
        notes="",
    )

    with pytest.raises(ValueError, match="numeric_target_ready"):
        simulated_summary_to_aggregate_length_observable(
            summary,
            task,
            phase="nematic",
            uncertainty=None,
            notes="fixture conversion",
        )


def test_simulated_summary_to_observable_converts_numeric_ready_task():
    from chromonic.observables import (
        LengthObservableExtractionTask,
        SimulatedAggregateLengthSummary,
        simulated_summary_to_aggregate_length_observable,
    )

    summary = SimulatedAggregateLengthSummary(
        label="soft_matter_trial",
        system="TP6EO2M",
        model="MARTINI_N1a",
        concentration_wt_percent=26.1,
        temperature_K=300.0,
        total_clusters=5,
        total_molecules=18,
        weighted_average_length=3.6,
        max_cluster_length=10,
        frame_start_ns=100.0,
        frame_end_ns=500.0,
    )
    task = LengthObservableExtractionTask(
        task_id="generate-soft-matter-cg-distribution",
        source_label="soft_matter_2020_cg",
        task_type="simulation_generation",
        status="numeric_target_ready",
        target_observable="aggregate_distribution",
        expected_artifact="data/observables/simulated_soft_matter_distribution.csv",
        next_action="Use validated summary",
        notes="",
    )

    observable = simulated_summary_to_aggregate_length_observable(
        summary,
        task,
        phase="nematic",
        uncertainty=0.4,
        notes="fixture conversion",
    )

    assert observable.label == "soft_matter_trial"
    assert observable.system == "TP6EO2M"
    assert observable.method == "simulation:MARTINI_N1a"
    assert observable.phase == "nematic"
    assert observable.average_length == 3.6
    assert observable.uncertainty == 0.4
    assert observable.source == "data/observables/simulated_soft_matter_distribution.csv"
    assert "total_clusters=5" in observable.notes
    assert "fixture conversion" in observable.notes
