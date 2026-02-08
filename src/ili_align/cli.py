"""
CLI entry point for the ILI alignment pipeline.

Run with: python -m ili_align.cli --run1 path --run2 path --outdir path
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from .config import PipelineConfig, MasterPipelineConfig
from .io import read_run
from .normalize import normalize_run, extract_references
from .references import match_references_simple
from .correction import apply_correction
from .matching import match_anomalies, classify_anomalies, generate_candidates, filter_anomalies
from .growth import compute_growth
from .outputs import write_outputs, generate_summary, print_summary


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="ili_align",
        description="Align two ILI inspection runs and match anomalies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple technique (default)
  python -m ili_align.cli --run1 data/run1.csv --run2 data/run2.csv \\
      --run1_year 2015 --run2_year 2022 --outdir output/ --delta_years 7

  # Master technique with tunable tolerances
  python -m ili_align.cli --run1 data/run1.csv --run2 data/run2.csv \\
      --run1_year 2015 --run2_year 2022 --outdir output/ --delta_years 7 \\
      --technique master --within_joint_gate 5.0 --clock_gate 30.0
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--run1", type=Path, required=True,
        help="Path to run1 data file (CSV or Excel)"
    )
    parser.add_argument(
        "--run2", type=Path, required=True,
        help="Path to run2 data file (CSV or Excel)"
    )
    parser.add_argument(
        "--run1_year", type=str, required=True, choices=["2007", "2015", "2022"],
        help="Schema year for run1"
    )
    parser.add_argument(
        "--run2_year", type=str, required=True, choices=["2007", "2015", "2022"],
        help="Schema year for run2"
    )
    parser.add_argument(
        "--outdir", type=Path, required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--delta_years", type=float, required=True,
        help="Time difference between runs in years"
    )
    
    # Optional sheet names for Excel files
    parser.add_argument(
        "--run1_sheet", type=str, default=None,
        help="Sheet name for run1 Excel file (optional)"
    )
    parser.add_argument(
        "--run2_sheet", type=str, default=None,
        help="Sheet name for run2 Excel file (optional)"
    )
    
    # Technique selection
    parser.add_argument(
        "--technique", type=str, default="simple", choices=["simple", "master"],
        help="Matching technique: 'simple' (default) or 'master'"
    )
    
    # === Simple technique parameters ===
    parser.add_argument(
        "--ref_window", type=float, default=50.0,
        help="Reference matching window in feet (default: 50, simple technique)"
    )
    parser.add_argument(
        "--dist_tol", type=float, default=10.0,
        help="Distance tolerance for anomaly matching in feet (default: 10, simple technique)"
    )
    
    # === Master technique parameters (TUNABLE) ===
    parser.add_argument(
        "--weld_window", type=float, default=30.0,
        help="Girth weld matching window in feet (default: 30, master technique)"
    )
    parser.add_argument(
        "--within_joint_gate", type=float, default=5.0,
        help="Within-joint axial distance gate in feet (default: 5, master technique, TUNABLE)"
    )
    parser.add_argument(
        "--clock_gate", type=float, default=30.0,
        help="Clock position tolerance in degrees (default: 30, both techniques, TUNABLE)"
    )
    parser.add_argument(
        "--require_id_od", type=bool, default=True,
        help="Require ID/OD match when available (default: True, master technique)"
    )
    parser.add_argument(
        "--neighbor_joint_tol", type=int, default=1,
        help="Allow matching in neighboring joints (default: 1, master technique)"
    )
    
    # === Shared parameters ===
    parser.add_argument(
        "--joint_tol", type=int, default=1,
        help="Joint number tolerance (default: 1)"
    )
    parser.add_argument(
        "--min_score", type=float, default=0.6,
        help="Minimum match score threshold (default: 0.6)"
    )
    parser.add_argument(
        "--min_margin", type=float, default=0.1,
        help="Minimum score margin for confident matches (default: 0.1)"
    )
    
    # Verbosity
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable verbose output"
    )
    
    return parser


def run_simple_pipeline(args: argparse.Namespace) -> int:
    """
    Execute the simple alignment pipeline.
    
    Args:
        args: Parsed command line arguments
    
    Returns:
        Exit code (0 for success, non-zero for error)
    """
    # Create configuration
    config = PipelineConfig(
        run1_year=args.run1_year,
        run2_year=args.run2_year,
        delta_years=args.delta_years,
        ref_match_window_ft=args.ref_window,
        dist_tol_ft=args.dist_tol,
        clock_tol_deg=args.clock_gate,
        joint_tol=args.joint_tol,
        min_match_score=args.min_score,
        min_score_margin=args.min_margin,
    )
    
    if args.verbose:
        print(f"Loading run1 from {args.run1}...")
    
    # Step 1: Read input files
    run1_raw = read_run(args.run1, args.run1_sheet)
    run2_raw = read_run(args.run2, args.run2_sheet)
    
    if args.verbose:
        print(f"  Run1: {len(run1_raw)} rows")
        print(f"  Run2: {len(run2_raw)} rows")
    
    # Step 2: Normalize to canonical schema
    if args.verbose:
        print("Normalizing data...")
    
    run1 = normalize_run(run1_raw, config.run1_year)
    run2 = normalize_run(run2_raw, config.run2_year)
    
    # Step 3: Extract reference points
    if args.verbose:
        print("Extracting reference points...")
    
    run1_refs = extract_references(run1, config)
    run2_refs = extract_references(run2, config)
    
    if args.verbose:
        print(f"  Run1 references: {len(run1_refs)}")
        print(f"  Run2 references: {len(run2_refs)}")
    
    # Step 4: Match references
    if args.verbose:
        print("Matching reference points...")
    
    anchors = match_references_simple(run1_refs, run2_refs, config)
    
    if args.verbose:
        print(f"  Anchors found: {len(anchors)}")
    
    if anchors.empty:
        print("WARNING: No reference anchors found. Distance correction will be identity.")
    
    # Step 5: Apply distance correction
    if args.verbose:
        print("Applying distance correction...")
    
    run2_corrected = apply_correction(run2, anchors)
    
    # Step 6: Match anomalies
    if args.verbose:
        print("Matching anomalies...")
    
    matched_pairs = match_anomalies(run1, run2_corrected, config)
    
    if args.verbose:
        print(f"  Matched pairs: {len(matched_pairs)}")
    
    # Step 7: Classify anomalies
    if args.verbose:
        print("Classifying anomalies...")
    
    # Generate candidates for uncertainty calculation
    run1_anomalies = filter_anomalies(run1)
    run2_anomalies = filter_anomalies(run2_corrected)
    candidates = generate_candidates(run1_anomalies, run2_anomalies, config)
    
    matched, new_anomalies, missing_anomalies, uncertain = classify_anomalies(
        run1, run2_corrected, matched_pairs, candidates, config
    )
    
    # Step 8: Compute growth rates
    if args.verbose:
        print("Computing growth rates...")
    
    matched_with_growth = compute_growth(matched, run1, run2_corrected, config.delta_years)
    
    # Step 9: Write outputs
    if args.verbose:
        print(f"Writing outputs to {args.outdir}...")
    
    output_files = write_outputs(
        outdir=args.outdir,
        run2_corrected=run2_corrected,
        matched_pairs=matched_with_growth,
        new_anomalies=new_anomalies,
        missing_anomalies=missing_anomalies,
        uncertain_matches=uncertain,
        anchors=anchors,
        run1=run1,
        run2=run2_corrected,
        config=config,
    )
    
    # Generate and print summary
    summary = generate_summary(
        run2_corrected=run2_corrected,
        matched_pairs=matched_with_growth,
        new_anomalies=new_anomalies,
        missing_anomalies=missing_anomalies,
        uncertain_matches=uncertain,
        anchors=anchors,
        run1=run1,
        run2=run2_corrected,
        config=config,
    )
    
    print_summary(summary)
    
    print(f"Output files written to: {args.outdir}")
    for name, path in output_files.items():
        print(f"  - {path.name}")
    
    return 0


def run_master_pipeline_cli(args: argparse.Namespace) -> int:
    """
    Execute the master-based alignment pipeline.
    
    Args:
        args: Parsed command line arguments
    
    Returns:
        Exit code (0 for success, non-zero for error)
    """
    from .master_pipeline import run_master_pipeline, write_master_outputs
    
    # Create configuration with tunable tolerances
    config = MasterPipelineConfig(
        master_year="2022",
        weld_match_window_ft=args.weld_window,
        within_joint_dist_gate_ft=args.within_joint_gate,
        clock_gate_deg=args.clock_gate,
        require_id_od_match=args.require_id_od,
        neighbor_joint_tolerance=args.neighbor_joint_tol,
        min_match_score=args.min_score,
        min_score_margin=args.min_margin,
    )
    
    # Update delta_years_map based on provided delta
    config.delta_years_map[(args.run1_year, args.run2_year)] = args.delta_years
    config.delta_years_map[(args.run2_year, args.run1_year)] = args.delta_years
    
    if args.verbose:
        print(f"\n{'='*60}")
        print("MASTER-BASED ALIGNMENT PIPELINE")
        print(f"{'='*60}")
        print(f"\nTunable parameters:")
        print(f"  Weld matching window: {config.weld_match_window_ft} ft")
        print(f"  Within-joint gate: {config.within_joint_dist_gate_ft} ft")
        print(f"  Clock gate: {config.clock_gate_deg} deg")
        print(f"  Require ID/OD match: {config.require_id_od_match}")
        print(f"  Neighbor joint tolerance: {config.neighbor_joint_tolerance}")
        print()
    
    # Run pipeline
    results = run_master_pipeline(
        run1_path=args.run1,
        run2_path=args.run2,
        run1_year=args.run1_year,
        run2_year=args.run2_year,
        config=config,
        run1_sheet=args.run1_sheet,
        run2_sheet=args.run2_sheet,
        verbose=args.verbose,
    )
    
    # Write outputs
    output_files = write_master_outputs(
        outdir=args.outdir,
        results=results,
        verbose=args.verbose,
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print("MASTER PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"\n  Source year: {results['source_year']}")
    print(f"  Master year: {results['master_year']}")
    print(f"  Delta years: {results['delta_years']}")
    print(f"\n  Weld matches: {results['weld_stats']['n_matches']}")
    if results['weld_stats'].get('mean_residual_ft'):
        print(f"  Mean weld residual: {results['weld_stats']['mean_residual_ft']:.2f} ft")
    print(f"\n  Matched anomalies: {len(results['matches'])}")
    print(f"  New (source only): {len(results['new_anomalies'])}")
    print(f"  Missing (master only): {len(results['missing_anomalies'])}")
    print(f"  Uncertain: {len(results['uncertain_matches'])}")
    print(f"{'='*60}\n")
    
    return 0


def run_pipeline(args: argparse.Namespace) -> int:
    """
    Execute the appropriate alignment pipeline based on technique.
    
    Args:
        args: Parsed command line arguments
    
    Returns:
        Exit code (0 for success, non-zero for error)
    """
    try:
        if args.technique == "master":
            return run_master_pipeline_cli(args)
        else:
            return run_simple_pipeline(args)
    
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"ERROR: Unexpected error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 3


def main() -> None:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args()
    
    exit_code = run_pipeline(args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
