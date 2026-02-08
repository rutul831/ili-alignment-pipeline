"""
Output generation for the ILI alignment pipeline.

Writes pipeline results to CSV files and generates summary JSON.
"""

import json
from pathlib import Path
from typing import Dict, Any
from datetime import datetime

import pandas as pd

from .io import write_csv
from .growth import get_growth_statistics
from .correction import get_correction_statistics


def write_outputs(
    outdir: Path,
    run2_corrected: pd.DataFrame,
    matched_pairs: pd.DataFrame,
    new_anomalies: pd.DataFrame,
    missing_anomalies: pd.DataFrame,
    uncertain_matches: pd.DataFrame,
    anchors: pd.DataFrame,
    run1: pd.DataFrame,
    run2: pd.DataFrame,
    config: "PipelineConfig"
) -> Dict[str, Path]:
    """
    Write all pipeline outputs to the specified directory.
    
    Creates the following files:
    - corrected_run2.csv: Run2 data with corrected distances
    - matched_pairs.csv: Matched anomalies with growth metrics
    - exceptions_new.csv: New anomalies in run2 not found in run1
    - exceptions_missing.csv: Run1 anomalies missing from run2
    - exceptions_uncertain.csv: Low-confidence matches
    - summary.json: Pipeline statistics and summary
    
    Args:
        outdir: Output directory path
        run2_corrected: Run2 DataFrame with corrected_distance_ft
        matched_pairs: DataFrame of matched pairs with growth
        new_anomalies: DataFrame of new anomalies
        missing_anomalies: DataFrame of missing anomalies
        uncertain_matches: DataFrame of uncertain matches
        anchors: Reference point anchors
        run1: Normalized run1 DataFrame
        run2: Normalized run2 DataFrame
        config: Pipeline configuration
    
    Returns:
        Dictionary mapping output names to file paths
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    output_files = {}
    
    # Write corrected run2
    corrected_path = outdir / "corrected_run2.csv"
    write_csv(run2_corrected, corrected_path)
    output_files["corrected_run2"] = corrected_path
    
    # Write matched pairs
    matched_path = outdir / "matched_pairs.csv"
    write_csv(matched_pairs, matched_path)
    output_files["matched_pairs"] = matched_path
    
    # Write exceptions
    new_path = outdir / "exceptions_new.csv"
    write_csv(new_anomalies, new_path)
    output_files["exceptions_new"] = new_path
    
    missing_path = outdir / "exceptions_missing.csv"
    write_csv(missing_anomalies, missing_path)
    output_files["exceptions_missing"] = missing_path
    
    uncertain_path = outdir / "exceptions_uncertain.csv"
    write_csv(uncertain_matches, uncertain_path)
    output_files["exceptions_uncertain"] = uncertain_path
    
    # Generate and write summary
    summary = generate_summary(
        run2_corrected=run2_corrected,
        matched_pairs=matched_pairs,
        new_anomalies=new_anomalies,
        missing_anomalies=missing_anomalies,
        uncertain_matches=uncertain_matches,
        anchors=anchors,
        run1=run1,
        run2=run2,
        config=config,
    )
    
    summary_path = outdir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    output_files["summary"] = summary_path
    
    return output_files


def generate_summary(
    run2_corrected: pd.DataFrame,
    matched_pairs: pd.DataFrame,
    new_anomalies: pd.DataFrame,
    missing_anomalies: pd.DataFrame,
    uncertain_matches: pd.DataFrame,
    anchors: pd.DataFrame,
    run1: pd.DataFrame,
    run2: pd.DataFrame,
    config: "PipelineConfig"
) -> Dict[str, Any]:
    """
    Generate a summary dictionary of pipeline results.
    
    Args:
        All output DataFrames and configuration
    
    Returns:
        Dictionary with summary statistics
    """
    from .matching import filter_anomalies
    
    run1_anomalies = filter_anomalies(run1)
    run2_anomalies = filter_anomalies(run2)
    
    summary = {
        "pipeline_version": "0.1.0",
        "generated_at": datetime.now().isoformat(),
        
        "configuration": {
            "run1_year": config.run1_year,
            "run2_year": config.run2_year,
            "delta_years": config.delta_years,
            "ref_match_window_ft": config.ref_match_window_ft,
            "dist_tol_ft": config.dist_tol_ft,
            "clock_tol_deg": config.clock_tol_deg,
            "joint_tol": config.joint_tol,
            "min_match_score": config.min_match_score,
            "min_score_margin": config.min_score_margin,
        },
        
        "input_counts": {
            "run1_total_rows": len(run1),
            "run2_total_rows": len(run2),
            "run1_anomalies": len(run1_anomalies),
            "run2_anomalies": len(run2_anomalies),
        },
        
        "reference_matching": {
            "n_anchors": len(anchors),
            "avg_anchor_quality": float(anchors["match_quality"].mean()) if not anchors.empty else None,
        },
        
        "correction_statistics": get_correction_statistics(run2_corrected, anchors),
        
        "matching_results": {
            "matched_count": len(matched_pairs),
            "new_count": len(new_anomalies),
            "missing_count": len(missing_anomalies),
            "uncertain_count": len(uncertain_matches),
            "match_rate_run2": len(matched_pairs) / len(run2_anomalies) if len(run2_anomalies) > 0 else 0,
            "match_rate_run1": len(matched_pairs) / len(run1_anomalies) if len(run1_anomalies) > 0 else 0,
        },
        
        "score_statistics": {
            "mean_score": float(matched_pairs["match_score"].mean()) if not matched_pairs.empty else None,
            "min_score": float(matched_pairs["match_score"].min()) if not matched_pairs.empty else None,
            "max_score": float(matched_pairs["match_score"].max()) if not matched_pairs.empty else None,
        },
        
        "growth_statistics": get_growth_statistics(matched_pairs),
    }
    
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    """
    Print a human-readable summary to console.
    
    Args:
        summary: Summary dictionary from generate_summary()
    """
    print("\n" + "=" * 60)
    print("ILI ALIGNMENT PIPELINE SUMMARY")
    print("=" * 60)
    
    print(f"\nConfiguration:")
    print(f"  Run1 Year: {summary['configuration']['run1_year']}")
    print(f"  Run2 Year: {summary['configuration']['run2_year']}")
    print(f"  Delta Years: {summary['configuration']['delta_years']}")
    
    print(f"\nInput Data:")
    print(f"  Run1: {summary['input_counts']['run1_total_rows']} rows, "
          f"{summary['input_counts']['run1_anomalies']} anomalies")
    print(f"  Run2: {summary['input_counts']['run2_total_rows']} rows, "
          f"{summary['input_counts']['run2_anomalies']} anomalies")
    
    print(f"\nReference Matching:")
    print(f"  Anchors found: {summary['reference_matching']['n_anchors']}")
    avg_quality = summary['reference_matching']['avg_anchor_quality']
    if avg_quality is not None:
        print(f"  Average quality: {avg_quality:.2f}")
    
    print(f"\nMatching Results:")
    results = summary['matching_results']
    print(f"  Matched: {results['matched_count']}")
    print(f"  New (run2 only): {results['new_count']}")
    print(f"  Missing (run1 only): {results['missing_count']}")
    print(f"  Uncertain: {results['uncertain_count']}")
    print(f"  Match rate (run2): {results['match_rate_run2']:.1%}")
    print(f"  Match rate (run1): {results['match_rate_run1']:.1%}")
    
    if summary['score_statistics']['mean_score'] is not None:
        print(f"\nScore Statistics:")
        print(f"  Mean: {summary['score_statistics']['mean_score']:.3f}")
        print(f"  Range: {summary['score_statistics']['min_score']:.3f} - "
              f"{summary['score_statistics']['max_score']:.3f}")
    
    growth = summary['growth_statistics']
    if growth.get('depth_rate_mean') is not None:
        print(f"\nGrowth Rates (depth %/year):")
        print(f"  Mean: {growth['depth_rate_mean']:.2f}")
        print(f"  Range: {growth['depth_rate_min']:.2f} to {growth['depth_rate_max']:.2f}")
        print(f"  Growing: {growth['depth_growing_count']}, "
              f"Stable: {growth['depth_stable_count']}, "
              f"Shrinking: {growth['depth_shrinking_count']}")
    
    print("\n" + "=" * 60 + "\n")
