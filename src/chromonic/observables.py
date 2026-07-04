"""Experimental or simulated calibration observables."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class AggregateLengthObservable:
    """Average aggregate-length target from experiment, simulation, or scenario."""

    label: str
    system: str
    method: str
    phase: str
    average_length: float
    uncertainty: Optional[float]
    source: str
    notes: str

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("label is required")
        if not np.isfinite(self.average_length) or self.average_length <= 0.0:
            raise ValueError("average_length must be finite and positive")
        if self.uncertainty is not None and (not np.isfinite(self.uncertainty) or self.uncertainty <= 0.0):
            raise ValueError("uncertainty must be finite and positive when provided")

    def target_tolerance(self, default: float) -> float:
        """Return uncertainty when present, otherwise the provided default."""

        if not np.isfinite(default) or default <= 0.0:
            raise ValueError("default tolerance must be finite and positive")
        return float(self.uncertainty if self.uncertainty is not None else default)


@dataclass(frozen=True)
class LengthObservableSourceCandidate:
    """Literature or simulation source that may yield a length observable."""

    label: str
    system: str
    method: str
    observable_kind: str
    extraction_status: str
    source_url: str
    notes: str

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("label is required")
        if not self.observable_kind:
            raise ValueError("observable_kind is required")
        if not self.extraction_status:
            raise ValueError("extraction_status is required")
        if not self.source_url:
            raise ValueError("source_url is required")

    @property
    def is_direct_average_length(self) -> bool:
        return self.observable_kind == "average_length" and self.extraction_status == "direct_numeric"


@dataclass(frozen=True)
class LengthObservableExtractionTask:
    """Action needed before a candidate source yields a numeric observable."""

    task_id: str
    source_label: str
    task_type: str
    status: str
    target_observable: str
    expected_artifact: str
    next_action: str
    notes: str

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ValueError("task_id is required")
        if not self.source_label:
            raise ValueError("source_label is required")
        if not self.task_type:
            raise ValueError("task_type is required")
        if not self.status:
            raise ValueError("status is required")
        if not self.target_observable:
            raise ValueError("target_observable is required")
        if not self.expected_artifact:
            raise ValueError("expected_artifact is required")
        if not self.next_action:
            raise ValueError("next_action is required")

    @property
    def is_numeric_target_ready(self) -> bool:
        return self.status == "numeric_target_ready"


@dataclass(frozen=True)
class LengthObservablePipelineAudit:
    """Coverage check for candidate sources and their extraction tasks."""

    source_count: int
    task_count: int
    numeric_ready_task_count: int
    pending_task_count: int
    sources_without_tasks: Tuple[str, ...]
    tasks_without_sources: Tuple[str, ...]

    @property
    def has_orphans(self) -> bool:
        return bool(self.sources_without_tasks or self.tasks_without_sources)


@dataclass(frozen=True)
class SimulatedAggregateLengthDistribution:
    """Cluster-length count extracted from a simulation trajectory window."""

    label: str
    system: str
    model: str
    concentration_wt_percent: float
    temperature_K: float
    cluster_length: int
    cluster_count: int
    frame_start_ns: float
    frame_end_ns: float
    source: str
    notes: str

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("label is required")
        if not self.system:
            raise ValueError("system is required")
        if not self.model:
            raise ValueError("model is required")
        if not np.isfinite(self.concentration_wt_percent) or self.concentration_wt_percent < 0.0:
            raise ValueError("concentration_wt_percent must be finite and nonnegative")
        if not np.isfinite(self.temperature_K) or self.temperature_K <= 0.0:
            raise ValueError("temperature_K must be finite and positive")
        if self.cluster_length <= 0:
            raise ValueError("cluster_length must be positive")
        if self.cluster_count <= 0:
            raise ValueError("cluster_count must be positive")
        if not np.isfinite(self.frame_start_ns) or self.frame_start_ns < 0.0:
            raise ValueError("frame_start_ns must be finite and nonnegative")
        if not np.isfinite(self.frame_end_ns) or self.frame_end_ns <= self.frame_start_ns:
            raise ValueError("frame_end_ns must be finite and greater than frame_start_ns")
        if not self.source:
            raise ValueError("source is required")


@dataclass(frozen=True)
class SimulatedAggregateLengthSummary:
    """Weighted summary of one simulated aggregate-length distribution."""

    label: str
    system: str
    model: str
    concentration_wt_percent: float
    temperature_K: float
    total_clusters: int
    total_molecules: int
    weighted_average_length: float
    max_cluster_length: int
    frame_start_ns: float
    frame_end_ns: float


def audit_length_observable_pipeline(
    sources: Sequence[LengthObservableSourceCandidate],
    tasks: Sequence[LengthObservableExtractionTask],
) -> LengthObservablePipelineAudit:
    """Check whether every literature source and extraction task is cross-linked."""

    source_labels = {source.label for source in sources}
    task_source_labels = {task.source_label for task in tasks}
    task_ids_by_missing_source = [
        task.task_id for task in tasks if task.source_label not in source_labels
    ]

    return LengthObservablePipelineAudit(
        source_count=len(sources),
        task_count=len(tasks),
        numeric_ready_task_count=sum(1 for task in tasks if task.is_numeric_target_ready),
        pending_task_count=sum(1 for task in tasks if task.status == "pending"),
        sources_without_tasks=tuple(sorted(source_labels - task_source_labels)),
        tasks_without_sources=tuple(sorted(task_ids_by_missing_source)),
    )


def summarize_simulated_aggregate_length_distribution(
    records: Sequence[SimulatedAggregateLengthDistribution],
) -> SimulatedAggregateLengthSummary:
    """Summarize cluster-count records from one simulation condition."""

    if not records:
        raise ValueError("at least one simulated distribution record is required")

    first = records[0]
    condition = (
        first.label,
        first.system,
        first.model,
        first.concentration_wt_percent,
        first.temperature_K,
        first.frame_start_ns,
        first.frame_end_ns,
    )
    for record in records[1:]:
        record_condition = (
            record.label,
            record.system,
            record.model,
            record.concentration_wt_percent,
            record.temperature_K,
            record.frame_start_ns,
            record.frame_end_ns,
        )
        if record_condition != condition:
            raise ValueError("records must share the same simulation condition")

    total_clusters = sum(record.cluster_count for record in records)
    total_molecules = sum(record.cluster_length * record.cluster_count for record in records)

    return SimulatedAggregateLengthSummary(
        label=first.label,
        system=first.system,
        model=first.model,
        concentration_wt_percent=first.concentration_wt_percent,
        temperature_K=first.temperature_K,
        total_clusters=total_clusters,
        total_molecules=total_molecules,
        weighted_average_length=total_molecules / total_clusters,
        max_cluster_length=max(record.cluster_length for record in records),
        frame_start_ns=first.frame_start_ns,
        frame_end_ns=first.frame_end_ns,
    )


def simulated_summary_to_aggregate_length_observable(
    summary: SimulatedAggregateLengthSummary,
    task: LengthObservableExtractionTask,
    phase: str,
    uncertainty: Optional[float],
    notes: str,
) -> AggregateLengthObservable:
    """Convert a numeric-ready simulated summary into a scalar length observable."""

    if not task.is_numeric_target_ready:
        raise ValueError("simulation task must be numeric_target_ready before conversion")
    if task.task_type != "simulation_generation":
        raise ValueError("simulation task must have task_type simulation_generation")
    if task.target_observable != "aggregate_distribution":
        raise ValueError("simulation task must target aggregate_distribution")

    summary_notes = (
        f"total_clusters={summary.total_clusters}; "
        f"total_molecules={summary.total_molecules}; "
        f"max_cluster_length={summary.max_cluster_length}; "
        f"frame_ns={summary.frame_start_ns:g}-{summary.frame_end_ns:g}"
    )
    combined_notes = summary_notes if not notes else f"{summary_notes}; {notes}"

    return AggregateLengthObservable(
        label=summary.label,
        system=summary.system,
        method=f"simulation:{summary.model}",
        phase=phase,
        average_length=summary.weighted_average_length,
        uncertainty=uncertainty,
        source=task.expected_artifact,
        notes=combined_notes,
    )


def _optional_float(value: str) -> Optional[float]:
    stripped = value.strip()
    if stripped == "":
        return None
    return float(stripped)


def load_aggregate_length_observables_csv(path: Union[str, Path]) -> List[AggregateLengthObservable]:
    """Load aggregate-length calibration targets from a CSV file."""

    csv_path = Path(path)
    observables: List[AggregateLengthObservable] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "label",
            "system",
            "method",
            "phase",
            "average_length",
            "uncertainty",
            "source",
            "notes",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"observable CSV must contain columns: {sorted(required)}")
        for row in reader:
            observables.append(
                AggregateLengthObservable(
                    label=row["label"].strip(),
                    system=row["system"].strip(),
                    method=row["method"].strip(),
                    phase=row["phase"].strip(),
                    average_length=float(row["average_length"]),
                    uncertainty=_optional_float(row["uncertainty"]),
                    source=row["source"].strip(),
                    notes=row["notes"].strip(),
                )
            )
    return observables


def load_length_observable_source_candidates_csv(path: Union[str, Path]) -> List[LengthObservableSourceCandidate]:
    """Load candidate sources for future aggregate-length observables."""

    csv_path = Path(path)
    candidates: List[LengthObservableSourceCandidate] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "label",
            "system",
            "method",
            "observable_kind",
            "extraction_status",
            "source_url",
            "notes",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"candidate source CSV must contain columns: {sorted(required)}")
        for row in reader:
            candidates.append(
                LengthObservableSourceCandidate(
                    label=row["label"].strip(),
                    system=row["system"].strip(),
                    method=row["method"].strip(),
                    observable_kind=row["observable_kind"].strip(),
                    extraction_status=row["extraction_status"].strip(),
                    source_url=row["source_url"].strip(),
                    notes=row["notes"].strip(),
                )
            )
    return candidates


def load_length_observable_extraction_tasks_csv(path: Union[str, Path]) -> List[LengthObservableExtractionTask]:
    """Load extraction tasks required to create numeric length observables."""

    csv_path = Path(path)
    tasks: List[LengthObservableExtractionTask] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "task_id",
            "source_label",
            "task_type",
            "status",
            "target_observable",
            "expected_artifact",
            "next_action",
            "notes",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"extraction task CSV must contain columns: {sorted(required)}")
        for row in reader:
            tasks.append(
                LengthObservableExtractionTask(
                    task_id=row["task_id"].strip(),
                    source_label=row["source_label"].strip(),
                    task_type=row["task_type"].strip(),
                    status=row["status"].strip(),
                    target_observable=row["target_observable"].strip(),
                    expected_artifact=row["expected_artifact"].strip(),
                    next_action=row["next_action"].strip(),
                    notes=row["notes"].strip(),
                )
            )
    return tasks


def load_simulated_aggregate_length_distribution_csv(
    path: Union[str, Path]
) -> List[SimulatedAggregateLengthDistribution]:
    """Load aggregate cluster-length counts extracted from simulation trajectories."""

    csv_path = Path(path)
    records: List[SimulatedAggregateLengthDistribution] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "label",
            "system",
            "model",
            "concentration_wt_percent",
            "temperature_K",
            "cluster_length",
            "cluster_count",
            "frame_start_ns",
            "frame_end_ns",
            "source",
            "notes",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"simulated distribution CSV must contain columns: {sorted(required)}")
        for row in reader:
            records.append(
                SimulatedAggregateLengthDistribution(
                    label=row["label"].strip(),
                    system=row["system"].strip(),
                    model=row["model"].strip(),
                    concentration_wt_percent=float(row["concentration_wt_percent"]),
                    temperature_K=float(row["temperature_K"]),
                    cluster_length=int(row["cluster_length"]),
                    cluster_count=int(row["cluster_count"]),
                    frame_start_ns=float(row["frame_start_ns"]),
                    frame_end_ns=float(row["frame_end_ns"]),
                    source=row["source"].strip(),
                    notes=row["notes"].strip(),
                )
            )
    return records
