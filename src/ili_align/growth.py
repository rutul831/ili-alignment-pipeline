"""
Growth rate calculations for matched anomaly pairs.

Computes depth, length, and width growth rates between inspection runs.
"""

from typing import Optional
import pandas as pd
import numpy as np


def compute_growth(
    matched_pairs: pd.DataFrame,
    run1: pd.DataFrame,
    run2: pd.DataFrame,
    delta_years: float
) -> pd.DataFrame:
    """
    Compute growth metrics for matched anomaly pairs.
    
    Calculates the change in depth, length, and width between runs,
    and computes annual growth rates based on delta_years.
    
    Args:
        matched_pairs: DataFrame with run1_row_id and run2_row_id columns
        run1: Normalized run1 DataFrame
        run2: Normalized run2 DataFrame  
        delta_years: Time difference between runs in years
    
    Returns:
        matched_pairs DataFrame with additional growth columns:
        - depth_growth: Change in depth (%)
        - depth_rate_per_year: Annual depth change rate (%/year)
        - length_growth: Change in length (inches)
        - length_rate_per_year: Annual length change rate (in/year)
        - width_growth: Change in width (inches)
        - width_rate_per_year: Annual width change rate (in/year)
    
    Examples:
        >>> growth_df = compute_growth(matched_pairs, run1, run2, delta_years=7)
        >>> print(growth_df[["depth_growth", "depth_rate_per_year"]])
    """
    if matched_pairs.empty:
        return _add_empty_growth_columns(matched_pairs)
    
    result = matched_pairs.copy()
    
    # Create lookup dictionaries for efficient access
    run1_lookup = run1.set_index("row_id").to_dict("index")
    run2_lookup = run2.set_index("row_id").to_dict("index")
    
    # Initialize growth columns
    result["depth_growth"] = np.nan
    result["depth_rate_per_year"] = np.nan
    result["length_growth"] = np.nan
    result["length_rate_per_year"] = np.nan
    result["width_growth"] = np.nan
    result["width_rate_per_year"] = np.nan
    
    for idx, row in result.iterrows():
        r1_id = row["run1_row_id"]
        r2_id = row["run2_row_id"]
        
        r1_data = run1_lookup.get(r1_id, {})
        r2_data = run2_lookup.get(r2_id, {})
        
        # Depth growth
        r1_depth = r1_data.get("depth_percent")
        r2_depth = r2_data.get("depth_percent")
        
        if pd.notna(r1_depth) and pd.notna(r2_depth):
            depth_growth = float(r2_depth) - float(r1_depth)
            result.at[idx, "depth_growth"] = depth_growth
            result.at[idx, "depth_rate_per_year"] = depth_growth / delta_years
        
        # Length growth
        r1_length = r1_data.get("length_in")
        r2_length = r2_data.get("length_in")
        
        if pd.notna(r1_length) and pd.notna(r2_length):
            length_growth = float(r2_length) - float(r1_length)
            result.at[idx, "length_growth"] = length_growth
            result.at[idx, "length_rate_per_year"] = length_growth / delta_years
        
        # Width growth
        r1_width = r1_data.get("width_in")
        r2_width = r2_data.get("width_in")
        
        if pd.notna(r1_width) and pd.notna(r2_width):
            width_growth = float(r2_width) - float(r1_width)
            result.at[idx, "width_growth"] = width_growth
            result.at[idx, "width_rate_per_year"] = width_growth / delta_years
    
    return result


def _add_empty_growth_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add empty growth columns to a DataFrame."""
    result = df.copy()
    for col in [
        "depth_growth", "depth_rate_per_year",
        "length_growth", "length_rate_per_year",
        "width_growth", "width_rate_per_year"
    ]:
        result[col] = np.nan
    return result


def get_growth_statistics(matched_with_growth: pd.DataFrame) -> dict:
    """
    Compute summary statistics for growth rates.
    
    Args:
        matched_with_growth: DataFrame with growth columns from compute_growth()
    
    Returns:
        Dictionary with growth statistics
    """
    stats = {}
    
    for metric in ["depth", "length", "width"]:
        rate_col = f"{metric}_rate_per_year"
        
        if rate_col in matched_with_growth.columns:
            rates = matched_with_growth[rate_col].dropna()
            
            if len(rates) > 0:
                stats[f"{metric}_rate_mean"] = float(rates.mean())
                stats[f"{metric}_rate_std"] = float(rates.std())
                stats[f"{metric}_rate_min"] = float(rates.min())
                stats[f"{metric}_rate_max"] = float(rates.max())
                stats[f"{metric}_rate_count"] = int(len(rates))
                
                # Count growing vs shrinking
                stats[f"{metric}_growing_count"] = int((rates > 0).sum())
                stats[f"{metric}_shrinking_count"] = int((rates < 0).sum())
                stats[f"{metric}_stable_count"] = int((rates == 0).sum())
    
    return stats


# TODO: Add growth trend analysis
# TODO: Add anomaly prioritization based on growth rate
# TODO: Add prediction of future depth based on growth rate
