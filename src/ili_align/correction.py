"""
Distance correction using piecewise linear interpolation.

Maps run2 distances to run1-equivalent distances using anchor points
established from reference matching.
"""

from typing import Callable, Tuple
import numpy as np
import pandas as pd


def build_piecewise_linear_mapper(anchors: pd.DataFrame) -> Callable[[float], float]:
    """
    Build a piecewise linear mapping function from anchor points.
    
    Uses linear interpolation between anchor points to convert run2 distances
    to run1-equivalent distances. Extrapolates beyond anchor range using
    the slope of the first/last segment.
    
    Args:
        anchors: DataFrame with columns run1_anchor_abs_ft, run2_anchor_abs_ft
    
    Returns:
        A callable f(x) that maps run2 distance -> run1 distance
    
    Examples:
        >>> mapper = build_piecewise_linear_mapper(anchors)
        >>> corrected_distance = mapper(1500.0)
    """
    if anchors.empty:
        # No anchors - return identity function
        return lambda x: x
    
    # Sort by run2 distance
    sorted_anchors = anchors.sort_values("run2_anchor_abs_ft")
    
    run2_points = sorted_anchors["run2_anchor_abs_ft"].values.astype(float)
    run1_points = sorted_anchors["run1_anchor_abs_ft"].values.astype(float)
    
    if len(run2_points) == 1:
        # Single anchor - apply constant offset
        offset = run1_points[0] - run2_points[0]
        return lambda x: x + offset
    
    # Calculate extrapolation slopes
    first_slope = (run1_points[1] - run1_points[0]) / (run2_points[1] - run2_points[0]) \
        if run2_points[1] != run2_points[0] else 1.0
    
    last_slope = (run1_points[-1] - run1_points[-2]) / (run2_points[-1] - run2_points[-2]) \
        if run2_points[-1] != run2_points[-2] else 1.0
    
    def mapper(x: float) -> float:
        """Map a run2 distance to run1-equivalent distance."""
        if np.isnan(x):
            return np.nan
        
        # Extrapolate below first anchor
        if x < run2_points[0]:
            return run1_points[0] + first_slope * (x - run2_points[0])
        
        # Extrapolate above last anchor
        if x > run2_points[-1]:
            return run1_points[-1] + last_slope * (x - run2_points[-1])
        
        # Interpolate between anchors
        return float(np.interp(x, run2_points, run1_points))
    
    return mapper


def build_piecewise_linear_mapper_vectorized(
    anchors: pd.DataFrame
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build a vectorized piecewise linear mapping function.
    
    More efficient for applying to entire arrays of distances.
    
    Args:
        anchors: DataFrame with columns run1_anchor_abs_ft, run2_anchor_abs_ft
    
    Returns:
        A callable f(x_array) that maps run2 distances -> run1 distances
    """
    if anchors.empty:
        return lambda x: x
    
    sorted_anchors = anchors.sort_values("run2_anchor_abs_ft")
    run2_points = sorted_anchors["run2_anchor_abs_ft"].values.astype(float)
    run1_points = sorted_anchors["run1_anchor_abs_ft"].values.astype(float)
    
    if len(run2_points) == 1:
        offset = run1_points[0] - run2_points[0]
        return lambda x: x + offset
    
    # Calculate extrapolation slopes
    first_slope = (run1_points[1] - run1_points[0]) / (run2_points[1] - run2_points[0]) \
        if run2_points[1] != run2_points[0] else 1.0
    
    last_slope = (run1_points[-1] - run1_points[-2]) / (run2_points[-1] - run2_points[-2]) \
        if run2_points[-1] != run2_points[-2] else 1.0
    
    def mapper_vec(x: np.ndarray) -> np.ndarray:
        """Map an array of run2 distances to run1-equivalent distances."""
        x = np.asarray(x, dtype=float)
        result = np.interp(x, run2_points, run1_points)
        
        # Handle extrapolation below first anchor
        below_mask = x < run2_points[0]
        result[below_mask] = run1_points[0] + first_slope * (x[below_mask] - run2_points[0])
        
        # Handle extrapolation above last anchor
        above_mask = x > run2_points[-1]
        result[above_mask] = run1_points[-1] + last_slope * (x[above_mask] - run2_points[-1])
        
        return result
    
    return mapper_vec


def apply_correction(
    run2: pd.DataFrame,
    anchors: pd.DataFrame
) -> pd.DataFrame:
    """
    Apply distance correction to all run2 rows.
    
    Adds a 'corrected_distance_ft' column to the DataFrame.
    
    Args:
        run2: Normalized run2 DataFrame with abs_distance_ft column
        anchors: Anchor points from reference matching
    
    Returns:
        run2 DataFrame with additional corrected_distance_ft column
    """
    result = run2.copy()
    
    mapper = build_piecewise_linear_mapper_vectorized(anchors)
    
    distances = result["abs_distance_ft"].values
    corrected = mapper(distances)
    
    result["corrected_distance_ft"] = corrected
    
    return result


def get_correction_statistics(
    run2: pd.DataFrame,
    anchors: pd.DataFrame
) -> dict:
    """
    Compute statistics about the distance correction.
    
    Args:
        run2: Normalized run2 DataFrame with corrected_distance_ft
        anchors: Anchor points from reference matching
    
    Returns:
        Dictionary with correction statistics
    """
    if "corrected_distance_ft" not in run2.columns:
        return {"error": "corrected_distance_ft not found"}
    
    diff = run2["corrected_distance_ft"] - run2["abs_distance_ft"]
    valid_diff = diff.dropna()
    
    stats = {
        "n_anchors": len(anchors),
        "mean_correction_ft": float(valid_diff.mean()) if len(valid_diff) > 0 else None,
        "std_correction_ft": float(valid_diff.std()) if len(valid_diff) > 0 else None,
        "min_correction_ft": float(valid_diff.min()) if len(valid_diff) > 0 else None,
        "max_correction_ft": float(valid_diff.max()) if len(valid_diff) > 0 else None,
    }
    
    return stats


# TODO: Implement alternative correction strategies:
# - Polynomial correction for non-linear drift
# - Spline interpolation for smoother correction
# - Robust correction that handles outlier anchors
