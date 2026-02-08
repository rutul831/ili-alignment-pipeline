"""
Master-based pipeline orchestrator.

Implements the hub-and-spoke alignment approach:
1. Normalize all runs to master schema
2. Match girth welds: source→master
3. Apply weld-span warping
4. Match anomalies within joints
5. Link through master for multi-year tracking
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import pandas as pd

from .config import MasterPipelineConfig
from .io import read_run, write_csv
from .master_normalize import normalize_to_master, extract_girth_welds, extract_anomalies
from .weld_matching import match_girth_welds, get_weld_match_statistics
from .weld_warping import apply_weld_warping, get_warping_statistics
from .joint_matching import match_within_joints, classify_joint_matches
from .growth import compute_growth
from .transitive_linking import link_through_master, merge_growth_across_years, get_linking_statistics


def run_master_pipeline(
    run1_path: Path,
    run2_path: Path,
    run1_year: str,
    run2_year: str,
    config: MasterPipelineConfig,
    run1_sheet: Optional[str] = None,
    run2_sheet: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run the master-based alignment pipeline for two runs.
    
    One run should be the master (2022), the other is a source run.
    
    Args:
        run1_path: Path to run1 data file
        run2_path: Path to run2 data file
        run1_year: Schema year for run1
        run2_year: Schema year for run2
        config: Master pipeline configuration
        run1_sheet: Sheet name for run1 (if Excel)
        run2_sheet: Sheet name for run2 (if Excel)
        verbose: Print progress messages
    
    Returns:
        Dictionary with all pipeline outputs
    """
    # Determine which is master and which is source
    if run2_year == config.master_year:
        master_path, master_sheet, master_year = run2_path, run2_sheet, run2_year
        source_path, source_sheet, source_year = run1_path, run1_sheet, run1_year
    elif run1_year == config.master_year:
        master_path, master_sheet, master_year = run1_path, run1_sheet, run1_year
        source_path, source_sheet, source_year = run2_path, run2_sheet, run2_year
    else:
        raise ValueError(
            f"One of the runs must be the master year ({config.master_year}). "
            f"Got {run1_year} and {run2_year}"
        )
    
    if verbose:
        print(f"Master run: {master_year} from {master_path}")
        print(f"Source run: {source_year} from {source_path}")
    
    # Step 1: Read and normalize
    if verbose:
        print("Reading and normalizing data...")
    
    master_raw = read_run(master_path, master_sheet)
    source_raw = read_run(source_path, source_sheet)
    
    master = normalize_to_master(master_raw, master_year, config.master_year)
    source = normalize_to_master(source_raw, source_year, config.master_year)
    
    if verbose:
        print(f"  Master: {len(master)} rows")
        print(f"  Source: {len(source)} rows")
    
    # Step 2: Extract girth welds
    if verbose:
        print("Extracting girth welds...")
    
    master_welds = extract_girth_welds(master)
    source_welds = extract_girth_welds(source)
    
    if verbose:
        print(f"  Master welds: {len(master_welds)}")
        print(f"  Source welds: {len(source_welds)}")
    
    # Step 3: Match girth welds
    if verbose:
        print("Matching girth welds...")
    
    weld_matches = match_girth_welds(source_welds, master_welds, config)
    weld_stats = get_weld_match_statistics(weld_matches)
    
    if verbose:
        print(f"  Matched welds: {weld_stats['n_matches']}")
        if weld_stats.get('mean_residual_ft'):
            print(f"  Mean residual: {weld_stats['mean_residual_ft']:.2f} ft")
    
    # Step 4: Apply weld-span warping
    if verbose:
        print("Applying weld-span warping...")
    
    source_warped = apply_weld_warping(source, weld_matches)
    warp_stats = get_warping_statistics(source_warped, weld_matches)
    
    if verbose and warp_stats.get('mean_correction_ft'):
        print(f"  Mean correction: {warp_stats['mean_correction_ft']:.2f} ft")
    
    # Step 5: Extract anomalies
    if verbose:
        print("Extracting anomalies...")
    
    master_anomalies = extract_anomalies(master)
    source_anomalies = extract_anomalies(source_warped)
    
    if verbose:
        print(f"  Master anomalies: {len(master_anomalies)}")
        print(f"  Source anomalies: {len(source_anomalies)}")
    
    # Step 6: Match anomalies within joints
    if verbose:
        print("Matching anomalies within joints...")
    
    matches = match_within_joints(source_anomalies, master_anomalies, config)
    
    if verbose:
        print(f"  Matched pairs: {len(matches)}")
    
    # Step 7: Classify anomalies
    if verbose:
        print("Classifying anomalies...")
    
    matched, new_anom, missing_anom, uncertain = classify_joint_matches(
        source_anomalies, master_anomalies, matches, config
    )
    
    # Step 8: Compute growth rates
    if verbose:
        print("Computing growth rates...")
    
    delta_years = config.get_delta_years(source_year)
    
    # Rename columns to match compute_growth expectations
    # source = run1 (earlier), master = run2 (later, 2022)
    matched_renamed = matched.rename(columns={
        "source_row_id": "run1_row_id",
        "master_row_id": "run2_row_id",
    })
    
    matched_with_growth = compute_growth(matched_renamed, source_warped, master, delta_years)
    
    return {
        "source_year": source_year,
        "master_year": master_year,
        "delta_years": delta_years,
        "master": master,
        "source_warped": source_warped,
        "weld_matches": weld_matches,
        "weld_stats": weld_stats,
        "warp_stats": warp_stats,
        "matches": matched_with_growth,
        "new_anomalies": new_anom,
        "missing_anomalies": missing_anom,
        "uncertain_matches": uncertain,
        "config": config,
    }


def run_three_way_pipeline(
    path_2007: Path,
    path_2015: Path,
    path_2022: Path,
    config: MasterPipelineConfig,
    sheet_2007: Optional[str] = None,
    sheet_2015: Optional[str] = None,
    sheet_2022: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run three-way alignment: 2007→2022 and 2015→2022, then link.
    
    Args:
        path_2007: Path to 2007 data
        path_2015: Path to 2015 data
        path_2022: Path to 2022 data
        config: Master pipeline configuration
        sheet_*: Sheet names for Excel files
        verbose: Print progress
    
    Returns:
        Dictionary with all outputs including transitive links
    """
    if verbose:
        print("\n=== 2015 → 2022 Alignment ===")
    
    results_2015 = run_master_pipeline(
        run1_path=path_2015,
        run2_path=path_2022,
        run1_year="2015",
        run2_year="2022",
        config=config,
        run1_sheet=sheet_2015,
        run2_sheet=sheet_2022,
        verbose=verbose,
    )
    
    if verbose:
        print("\n=== 2007 → 2022 Alignment ===")
    
    results_2007 = run_master_pipeline(
        run1_path=path_2007,
        run2_path=path_2022,
        run1_year="2007",
        run2_year="2022",
        config=config,
        run1_sheet=sheet_2007,
        run2_sheet=sheet_2022,
        verbose=verbose,
    )
    
    if verbose:
        print("\n=== Transitive Linking ===")
    
    # Link through master
    transitive = link_through_master(
        matches_2015_2022=results_2015["matches"],
        matches_2007_2022=results_2007["matches"],
    )
    
    link_stats = get_linking_statistics(transitive)
    
    if verbose:
        print(f"  Master anomalies matched: {link_stats['n_master_matched']}")
        print(f"  Fully linked (all 3 years): {link_stats['n_fully_linked']}")
    
    # Merge growth across years
    multi_year_growth = merge_growth_across_years(
        transitive_links=transitive,
        matches_2007_2022=results_2007["matches"],
        matches_2015_2022=results_2015["matches"],
        delta_2007_2022=config.get_delta_years("2007"),
        delta_2015_2022=config.get_delta_years("2015"),
    )
    
    return {
        "results_2007_2022": results_2007,
        "results_2015_2022": results_2015,
        "transitive_links": transitive,
        "multi_year_growth": multi_year_growth,
        "link_stats": link_stats,
    }


def write_master_outputs(
    outdir: Path,
    results: Dict[str, Any],
    verbose: bool = False,
) -> Dict[str, Path]:
    """
    Write master pipeline outputs to files.
    
    Args:
        outdir: Output directory
        results: Output from run_master_pipeline()
        verbose: Print progress
    
    Returns:
        Dictionary of output file paths
    """
    import json
    from datetime import datetime
    
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    output_files = {}
    
    # Source run with warped distances
    source_year = results["source_year"]
    warped_path = outdir / f"warped_{source_year}.csv"
    write_csv(results["source_warped"], warped_path)
    output_files[f"warped_{source_year}"] = warped_path
    
    # Matched pairs
    matches_path = outdir / f"matched_{source_year}_to_master.csv"
    write_csv(results["matches"], matches_path)
    output_files["matched_pairs"] = matches_path
    
    # Weld matches
    welds_path = outdir / f"weld_matches_{source_year}.csv"
    write_csv(results["weld_matches"], welds_path)
    output_files["weld_matches"] = welds_path
    
    # Exceptions
    new_path = outdir / "exceptions_new.csv"
    write_csv(results["new_anomalies"], new_path)
    output_files["exceptions_new"] = new_path
    
    missing_path = outdir / "exceptions_missing.csv"
    write_csv(results["missing_anomalies"], missing_path)
    output_files["exceptions_missing"] = missing_path
    
    uncertain_path = outdir / "exceptions_uncertain.csv"
    write_csv(results["uncertain_matches"], uncertain_path)
    output_files["exceptions_uncertain"] = uncertain_path
    
    # Summary JSON
    summary = {
        "pipeline_version": "0.2.0",
        "technique": "master",
        "generated_at": datetime.now().isoformat(),
        "source_year": source_year,
        "master_year": results["master_year"],
        "delta_years": results["delta_years"],
        "weld_matching": results["weld_stats"],
        "warping": results["warp_stats"],
        "matching_results": {
            "matched_count": len(results["matches"]),
            "new_count": len(results["new_anomalies"]),
            "missing_count": len(results["missing_anomalies"]),
            "uncertain_count": len(results["uncertain_matches"]),
        },
        "config": {
            "weld_match_window_ft": results["config"].weld_match_window_ft,
            "within_joint_dist_gate_ft": results["config"].within_joint_dist_gate_ft,
            "clock_gate_deg": results["config"].clock_gate_deg,
            "require_id_od_match": results["config"].require_id_od_match,
        },
    }
    
    summary_path = outdir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    output_files["summary"] = summary_path
    
    if verbose:
        print(f"\nOutput files written to: {outdir}")
        for name, path in output_files.items():
            print(f"  - {path.name}")
    
    return output_files
