# ILI Alignment Pipeline

A modular Python data pipeline for aligning two ILI (In-Line Inspection) runs and matching anomalies between them.

## Features

- **Schema Normalization**: Supports 2007, 2015, and 2022 ILI data formats
- **Reference Matching**: Aligns runs using fixed features (welds, valves, taps, etc.)
- **Distance Correction**: Piecewise linear correction for odometer drift
- **Anomaly Matching**: Multi-gate candidate generation with weighted scoring
- **Growth Analysis**: Computes depth, length, and width growth rates
- **Exception Reporting**: Identifies new, missing, and uncertain anomalies

## Installation

```bash
cd TidalHack_RCP
pip install pandas numpy
```

For running tests:
```bash
pip install pytest
```

## Quick Start

```bash
python -m ili_align.cli \
  --run1 data/run1.csv \
  --run2 data/run2.csv \
  --run1_year 2015 \
  --run2_year 2022 \
  --outdir output/ \
  --delta_years 7
```

### Using Excel Files with Multiple Sheets

```bash
python -m ili_align.cli \
  --run1 ILIDataV2.xlsx --run1_sheet "2015" \
  --run2 ILIDataV2.xlsx --run2_sheet "2022" \
  --run1_year 2015 --run2_year 2022 \
  --outdir output/ --delta_years 7
```

## CLI Options

| Option | Required | Description |
|--------|----------|-------------|
| `--run1` | Yes | Path to run1 data file (CSV or Excel) |
| `--run2` | Yes | Path to run2 data file (CSV or Excel) |
| `--run1_year` | Yes | Schema year for run1: `2007`, `2015`, `2022` |
| `--run2_year` | Yes | Schema year for run2: `2007`, `2015`, `2022` |
| `--outdir` | Yes | Output directory |
| `--delta_years` | Yes | Time difference between runs (years) |
| `--run1_sheet` | No | Sheet name for run1 Excel file |
| `--run2_sheet` | No | Sheet name for run2 Excel file |
| `--ref_window` | No | Reference matching window in feet (default: 50) |
| `--dist_tol` | No | Distance tolerance for anomaly matching (default: 10 ft) |
| `--clock_tol` | No | Clock position tolerance (default: 30°) |
| `--min_score` | No | Minimum match score threshold (default: 0.6) |
| `-v` | No | Verbose output |

## Output Files

| File | Description |
|------|-------------|
| `corrected_run2.csv` | Run2 with corrected distances |
| `matched_pairs.csv` | Matched anomalies with growth metrics |
| `exceptions_new.csv` | New anomalies in run2 (not in run1) |
| `exceptions_missing.csv` | Missing anomalies from run1 (not in run2) |
| `exceptions_uncertain.csv` | Low-confidence matches |
| `summary.json` | Pipeline statistics |

## Project Structure

```
src/ili_align/
├── __init__.py      # Package init
├── cli.py           # CLI entry point
├── config.py        # Configuration dataclasses
├── io.py            # File I/O utilities
├── normalize.py     # Schema normalization
├── references.py    # Reference point matching
├── correction.py    # Distance correction
├── matching.py      # Anomaly matching & scoring
├── growth.py        # Growth rate calculations
└── outputs.py       # Output generation
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Algorithm Overview

1. **Normalize** both runs to canonical schema
2. **Extract references** (welds, valves, etc.) from both runs
3. **Match references** using nearest-neighbor with monotonic constraint
4. **Build correction function** via piecewise linear interpolation
5. **Apply correction** to run2 distances
6. **Generate candidates** using distance/clock/joint gates
7. **Score candidates** on distance, clock, depth, dimensions
8. **Greedy assignment** for one-to-one matching
9. **Compute growth rates** for matched pairs
10. **Classify** anomalies as matched/new/missing/uncertain

## Extending the Pipeline

The pipeline is designed for extensibility. Key extension points are marked with `# TODO` comments:

- **Alternative matching strategies**: `references.py`, `matching.py`
- **Custom scoring functions**: `matching.py`
- **Different correction algorithms**: `correction.py`
- **Additional input formats**: `io.py`

## License

MIT
