"""
Master-centric normalization for ILI alignment.

Uses 2022 as the master schema and computes within-joint positions.
"""

from typing import Optional
import pandas as pd
import numpy as np

from .normalize import normalize_run, parse_clock_to_degrees


def normalize_to_master(
    df: pd.DataFrame,
    year: str,
    master_year: str = "2022"
) -> pd.DataFrame:
    """
    Normalize a run to the master-centric schema.
    
    Extends the base normalization with:
    - Consistent joint_id field
    - within_joint_ft: position within the current joint
    - chainage_ft: alias for abs_distance_ft
    
    Args:
        df: Raw input DataFrame
        year: Schema year of the input
        master_year: Master year for reference (default 2022)
    
    Returns:
        DataFrame with master-centric columns
    """
    # Start with base normalization
    result = normalize_run(df, year)
    
    # Add chainage as alias for abs_distance_ft
    result["chainage_ft"] = result["abs_distance_ft"]
    
    # Compute within_joint_ft
    result["within_joint_ft"] = compute_within_joint_ft(result, year)
    
    # Ensure joint_id is clean integer where possible
    result["joint_id"] = result["joint_number"].apply(_clean_joint_id)
    
    return result


def compute_within_joint_ft(df: pd.DataFrame, year: str) -> pd.Series:
    """
    Compute the position within the current joint.
    
    For 2022: Uses Distance to U/S GW directly (already in rel_to_upstream_weld_ft)
    For others: Computes as chainage minus joint start chainage (from upstream weld)
    
    Args:
        df: Normalized DataFrame
        year: Schema year
    
    Returns:
        Series with within-joint position in feet
    """
    if year == "2022":
        # 2022 has explicit distance to upstream girth weld
        # Note: In normalized schema this is rel_to_upstream_weld_ft
        return df["rel_to_upstream_weld_ft"].copy()
    else:
        # For other years, compute from upstream weld absolute position
        # within_joint = chainage - upstream_weld_abs_ft
        if "upstream_weld_abs_ft" in df.columns:
            within = df["abs_distance_ft"] - df["upstream_weld_abs_ft"]
            return within
        else:
            # Fallback: use rel_to_upstream if available (may be negative)
            rel = df["rel_to_upstream_weld_ft"]
            # Convert negative values to positive (distance magnitude)
            return rel.abs()


def _clean_joint_id(value) -> Optional[int]:
    """
    Clean joint number to integer ID.
    
    Args:
        value: Raw joint number (may be float, int, or string)
    
    Returns:
        Integer joint ID or None
    """
    if pd.isna(value):
        return None
    try:
        # Handle float -> int conversion
        int_val = int(float(value))
        return int_val
    except (ValueError, TypeError):
        return None


def extract_girth_welds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract girth weld rows from a normalized run.
    
    Girth welds are the primary alignment anchors for the master-based technique.
    
    Args:
        df: Normalized DataFrame
    
    Returns:
        DataFrame containing only girth weld rows
    """
    if "event_type" not in df.columns:
        return pd.DataFrame()
    
    # Match "Girth Weld" case-insensitively
    def is_girth_weld(event_type) -> bool:
        if pd.isna(event_type):
            return False
        return "girth" in str(event_type).lower() and "weld" in str(event_type).lower()
    
    mask = df["event_type"].apply(is_girth_weld)
    welds = df[mask].copy()
    
    # Ensure we have valid positions
    welds = welds[welds["abs_distance_ft"].notna()]
    
    # Sort by chainage
    welds = welds.sort_values("abs_distance_ft").reset_index(drop=True)
    
    # Add weld index for matching
    welds["weld_idx"] = range(len(welds))
    
    return welds


def extract_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract anomaly rows (metal loss, dents, etc.) from a normalized run.
    
    Args:
        df: Normalized DataFrame
    
    Returns:
        DataFrame containing only anomaly rows
    """
    # An anomaly has depth, length, width, or internal/external classification
    has_depth = df["depth_percent"].notna()
    has_length = df["length_in"].notna()
    has_width = df["width_in"].notna()
    has_side = df["internal_external"].notna()
    
    mask = has_depth | has_length | has_width | has_side
    
    anomalies = df[mask].copy()
    return anomalies
