"""
Piecewise distance warping per weld span.

Applies linear transformation within each span between matched welds
to align source run chainage to master run.
"""

from typing import Callable, List, Tuple, Optional
import numpy as np
import pandas as pd


def build_weld_span_mapper(weld_matches: pd.DataFrame) -> Callable[[float], float]:
    """
    Build a piecewise linear warping function from weld matches.
    
    For each span k between consecutive matched welds:
    - Linear transform so source span length matches master span length
    
    This removes cumulative drift while preserving local ordering.
    
    Args:
        weld_matches: DataFrame from match_girth_welds() with
                      source_chainage_ft and master_chainage_ft
    
    Returns:
        Callable f(x) mapping source chainage to master-equivalent chainage
    """
    if weld_matches.empty:
        return lambda x: x  # Identity if no matches
    
    # Sort by source chainage
    sorted_matches = weld_matches.sort_values("source_chainage_ft")
    
    src_points = sorted_matches["source_chainage_ft"].values.astype(float)
    mst_points = sorted_matches["master_chainage_ft"].values.astype(float)
    
    if len(src_points) == 1:
        # Single weld: apply constant offset
        offset = mst_points[0] - src_points[0]
        return lambda x: x + offset
    
    # Pre-compute span parameters for extrapolation
    first_slope = _safe_slope(src_points[0], src_points[1], mst_points[0], mst_points[1])
    last_slope = _safe_slope(src_points[-2], src_points[-1], mst_points[-2], mst_points[-1])
    
    def warp(x: float) -> float:
        """Warp source chainage to master-equivalent."""
        if np.isnan(x):
            return np.nan
        
        # Extrapolate below first weld
        if x < src_points[0]:
            return mst_points[0] + first_slope * (x - src_points[0])
        
        # Extrapolate above last weld
        if x > src_points[-1]:
            return mst_points[-1] + last_slope * (x - src_points[-1])
        
        # Find the span this point falls into
        for i in range(len(src_points) - 1):
            if src_points[i] <= x <= src_points[i + 1]:
                # Linear interpolation within this span
                src_start, src_end = src_points[i], src_points[i + 1]
                mst_start, mst_end = mst_points[i], mst_points[i + 1]
                
                if src_end == src_start:
                    return mst_start
                
                # Fraction through the source span
                frac = (x - src_start) / (src_end - src_start)
                # Map to master span
                return mst_start + frac * (mst_end - mst_start)
        
        # Fallback (shouldn't reach here)
        return float(np.interp(x, src_points, mst_points))
    
    return warp


def build_weld_span_mapper_vectorized(
    weld_matches: pd.DataFrame
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build a vectorized weld-span warping function.
    
    More efficient for applying to arrays of chainages.
    """
    if weld_matches.empty:
        return lambda x: np.asarray(x, dtype=float)
    
    sorted_matches = weld_matches.sort_values("source_chainage_ft")
    src_points = sorted_matches["source_chainage_ft"].values.astype(float)
    mst_points = sorted_matches["master_chainage_ft"].values.astype(float)
    
    if len(src_points) == 1:
        offset = mst_points[0] - src_points[0]
        return lambda x: np.asarray(x, dtype=float) + offset
    
    first_slope = _safe_slope(src_points[0], src_points[1], mst_points[0], mst_points[1])
    last_slope = _safe_slope(src_points[-2], src_points[-1], mst_points[-2], mst_points[-1])
    
    def warp_vec(x: np.ndarray) -> np.ndarray:
        """Warp array of source chainages to master-equivalent."""
        x = np.asarray(x, dtype=float)
        result = np.interp(x, src_points, mst_points)
        
        # Extrapolate below first weld using first span slope
        below = x < src_points[0]
        result[below] = mst_points[0] + first_slope * (x[below] - src_points[0])
        
        # Extrapolate above last weld using last span slope
        above = x > src_points[-1]
        result[above] = mst_points[-1] + last_slope * (x[above] - src_points[-1])
        
        return result
    
    return warp_vec


def _safe_slope(x1: float, x2: float, y1: float, y2: float) -> float:
    """Compute slope safely, returning 1.0 if x range is zero."""
    if x2 == x1:
        return 1.0
    return (y2 - y1) / (x2 - x1)


def apply_weld_warping(
    source_run: pd.DataFrame,
    weld_matches: pd.DataFrame
) -> pd.DataFrame:
    """
    Apply weld-span warping to a source run.
    
    Adds 'warped_chainage_ft' column with master-equivalent chainages.
    Also updates 'within_joint_ft' to be relative to warped positions.
    
    Args:
        source_run: Normalized source run DataFrame
        weld_matches: Weld matches from match_girth_welds()
    
    Returns:
        Source run with warped_chainage_ft column
    """
    result = source_run.copy()
    
    warp = build_weld_span_mapper_vectorized(weld_matches)
    
    chainages = result["abs_distance_ft"].values
    warped = warp(chainages)
    
    result["warped_chainage_ft"] = warped
    
    # Compute warped within-joint position
    # This is the position relative to the upstream weld after warping
    if "upstream_weld_abs_ft" in result.columns:
        upstream_warped = warp(result["upstream_weld_abs_ft"].values)
        result["warped_within_joint_ft"] = warped - upstream_warped
    else:
        # Fallback: keep original within_joint_ft
        result["warped_within_joint_ft"] = result.get("within_joint_ft", np.nan)
    
    return result


def get_warping_statistics(
    source_run: pd.DataFrame,
    weld_matches: pd.DataFrame
) -> dict:
    """
    Compute statistics about distance warping.
    
    Args:
        source_run: Source run with warped_chainage_ft
        weld_matches: Weld matches used for warping
    
    Returns:
        Dictionary with warping statistics
    """
    if "warped_chainage_ft" not in source_run.columns:
        return {"error": "warped_chainage_ft not found"}
    
    correction = source_run["warped_chainage_ft"] - source_run["abs_distance_ft"]
    valid = correction.dropna()
    
    # Compute span statistics
    span_lengths = []
    if not weld_matches.empty:
        sorted_matches = weld_matches.sort_values("source_chainage_ft")
        src_points = sorted_matches["source_chainage_ft"].values
        mst_points = sorted_matches["master_chainage_ft"].values
        
        for i in range(len(src_points) - 1):
            src_span = src_points[i + 1] - src_points[i]
            mst_span = mst_points[i + 1] - mst_points[i]
            if src_span > 0:
                span_lengths.append({
                    "span_idx": i,
                    "source_span_ft": src_span,
                    "master_span_ft": mst_span,
                    "stretch_factor": mst_span / src_span,
                })
    
    return {
        "n_weld_spans": len(weld_matches) - 1 if len(weld_matches) > 1 else 0,
        "mean_correction_ft": float(valid.mean()) if len(valid) > 0 else None,
        "std_correction_ft": float(valid.std()) if len(valid) > 0 else None,
        "min_correction_ft": float(valid.min()) if len(valid) > 0 else None,
        "max_correction_ft": float(valid.max()) if len(valid) > 0 else None,
        "span_details": span_lengths[:10],  # First 10 spans
    }
