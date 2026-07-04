"""Experimental or simulated calibration observables."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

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
