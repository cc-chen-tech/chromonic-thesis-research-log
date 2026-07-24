# Chapter 5 durable L400 quartic-direction runner

## Purpose

The exact four-mode quartic reconstruction needs 35 Arb direction intervals.
Earlier ad hoc long runs wrote progress under `/tmp`, so interruption could
discard scientifically expensive work. The production runner is now:

```text
scripts/run_chapter5_wlc_quartic_directions_l400.py
```

It uses the exact direction ordering from
`chapter5_wlc_quartic_direction_design()`.

## Durability contract

After every completed direction the runner atomically replaces a persistent
JSON checkpoint. The checkpoint contains:

- the L400 stationary-source SHA-256 fingerprint;
- the exact 35-direction design SHA-256 fingerprint;
- Python, NumPy, and python-flint versions;
- the direction index and integer vector;
- lower and upper Arb interval endpoints;
- the Arb closure flag and elapsed time.

Resume rejects a changed source, direction design, schema, or runtime version.
Already completed directions are never recomputed. A failure during one
direction leaves every earlier atomic result intact.

The default ignored checkpoint is:

```text
.chapter5-checkpoints/chapter5-wlc-quartic-l400.json
```

The run can be bounded, for example:

```bash
PYTHONPATH=src .venv-rigorous/bin/python \
  scripts/run_chapter5_wlc_quartic_directions_l400.py \
  --max-new-directions 1
```

Rerunning the same command resumes at the first missing direction. Progress
can be inspected without rebuilding the L400 source:

```bash
PYTHONPATH=src .venv-rigorous/bin/python \
  scripts/run_chapter5_wlc_quartic_directions_l400.py --status-only
```

Only `35/35`, closed Arb intervals are passed to the exact rational
coefficient reconstruction and unit-sphere bound. A partial checkpoint never
prints the completion pass marker.

## Pinned environment

The local strict environment used on 2026-07-24 reports:

```text
Python       3.9.6
NumPy        2.0.2
python-flint 0.6.0
pytest       8.4.2
```

The package pins are in `requirements-chapter5-rigorous.txt`. The isolated
local `.venv-rigorous` and checkpoints are ignored rather than committed.

## Claim boundary

This closes resumability and provenance, not the 35 scientific direction
intervals. The direction run should begin only after the smoothed high-sector
certificate establishes that retaining `P2,P4,P6,P8` is sufficient. Until
then the exact quartic design remains a conditional low-block route.
