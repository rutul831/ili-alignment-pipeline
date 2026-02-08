"""
Data normalization layer for ILI run datasets.

Maps heterogeneous input schemas (2007, 2015, 2022) to a canonical format
for consistent downstream processing.
"""

import re
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

from .config import PipelineConfig, CANONICAL_COLUMNS


# Column mappings from source schemas to canonical names
# Keys are source column patterns (case-insensitive), values are canonical names

COLUMN_MAP_2007: Dict[str, str] = {
    "j. no.": "joint_number",
    "j. len [ft]": "joint_length_ft",
    "t [in]": "wall_thickness_in",
    "to u/s w. [ft]": "rel_to_upstream_weld_ft",
    "log dist. [ft]": "abs_distance_ft",
    "event": "event_type",
    "depth [%]": "depth_percent",
    "length [in]": "length_in",
    "width [in]": "width_in",
    "o'clock": "clock_time",
    "internal": "internal_external",
    "comment": "comments",
}

COLUMN_MAP_2015: Dict[str, str] = {
    "j. no.": "joint_number",
    "j. len [ft]": "joint_length_ft",
    "wt [in]": "wall_thickness_in",
    "to u/s w. [ft]": "rel_to_upstream_weld_ft",
    "to d/s w. [ft]": "rel_to_downstream_weld_ft",
    "log dist. [ft]": "abs_distance_ft",
    "event description": "event_type",
    "depth [%]": "depth_percent",
    "length [in]": "length_in",
    "width [in]": "width_in",
    "o'clock": "clock_time",
    "id/od": "internal_external",
    "comments": "comments",
}

COLUMN_MAP_2022: Dict[str, str] = {
    "joint number": "joint_number",
    "joint length [ft]": "joint_length_ft",
    "wt [in]": "wall_thickness_in",
    "distance to u/s gw": "rel_to_upstream_weld_ft",
    "distance to d/s gw": "rel_to_downstream_weld_ft",
    "ili wheel count": "abs_distance_ft",
    "event description": "event_type",
    "metal loss depth": "depth_percent",
    "length [in]": "length_in",
    "width [in]": "width_in",
    "o'clock": "clock_time",
    "id/od": "internal_external",
    "comments": "comments",
}

SCHEMA_MAPS = {
    "2007": COLUMN_MAP_2007,
    "2015": COLUMN_MAP_2015,
    "2022": COLUMN_MAP_2022,
}


def normalize_run(df: pd.DataFrame, year: str) -> pd.DataFrame:
    """
    Normalize an ILI run dataset to the canonical schema.
    
    Args:
        df: Raw input DataFrame from an ILI run
        year: Schema year ('2007', '2015', '2022')
    
    Returns:
        DataFrame with canonical column names and derived fields
    
    Raises:
        ValueError: If year is not supported
    
    Examples:
        >>> normalized = normalize_run(raw_df, "2022")
        >>> assert "abs_distance_ft" in normalized.columns
    """
    if year not in SCHEMA_MAPS:
        raise ValueError(f"Unsupported year: {year}. Must be one of {list(SCHEMA_MAPS.keys())}")
    
    column_map = SCHEMA_MAPS[year]
    
    # Create a new DataFrame with mapped columns
    result = pd.DataFrame()
    
    # Map columns using case-insensitive matching
    source_cols_lower = {col.lower().strip(): col for col in df.columns}
    
    for pattern, canonical_name in column_map.items():
        # Find matching source column
        matched_col = None
        pattern_lower = pattern.lower()
        
        for src_lower, src_original in source_cols_lower.items():
            # Check if pattern is contained in source column name
            if pattern_lower in src_lower:
                matched_col = src_original
                break
        
        if matched_col is not None:
            result[canonical_name] = df[matched_col].copy()
        else:
            # Column not found, create with NaN
            result[canonical_name] = np.nan
    
    # Add run_year
    result["run_year"] = year
    
    # Generate unique row_id
    result["row_id"] = [f"{year}_{i:06d}" for i in range(len(result))]
    
    # Parse clock time to degrees
    result["clock_degrees"] = result["clock_time"].apply(parse_clock_to_degrees)
    
    # Normalize internal_external values
    result["internal_external"] = result["internal_external"].apply(_normalize_internal_external)
    
    # Compute upstream_weld_abs_ft
    result["upstream_weld_abs_ft"] = _compute_upstream_weld_abs(
        result["abs_distance_ft"],
        result["rel_to_upstream_weld_ft"]
    )
    
    # Ensure all canonical columns exist (fill missing with NaN)
    for col in CANONICAL_COLUMNS:
        if col not in result.columns:
            result[col] = np.nan
    
    # Add derived column
    if "upstream_weld_abs_ft" not in result.columns:
        result["upstream_weld_abs_ft"] = np.nan
    
    return result


def parse_clock_to_degrees(clock_str: Optional[str]) -> Optional[float]:
    """
    Convert a clock position string to degrees.
    
    Clock positions are mapped as:
        12:00 -> 0 degrees (top of pipe)
        3:00  -> 90 degrees
        6:00  -> 180 degrees
        9:00  -> 270 degrees
    
    Args:
        clock_str: Time string in hh:mm or hh:mm:ss format
    
    Returns:
        Angle in degrees (0-360), or None if parsing fails
    
    Examples:
        >>> parse_clock_to_degrees("12:00:00")
        0.0
        >>> parse_clock_to_degrees("03:00")
        90.0
        >>> parse_clock_to_degrees("6:00")
        180.0
        >>> parse_clock_to_degrees("09:30")
        105.0
    """
    if clock_str is None or pd.isna(clock_str):
        return None
    
    clock_str = str(clock_str).strip()
    
    if not clock_str:
        return None
    
    # Try parsing hh:mm:ss or hh:mm format
    time_pattern = r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$"
    match = re.match(time_pattern, clock_str)
    
    if not match:
        return None
    
    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = int(match.group(3)) if match.group(3) else 0
    
    # Validate ranges
    if hours > 12 or minutes >= 60 or seconds >= 60:
        return None
    
    # Convert to degrees
    # 12 hours = 360 degrees, so 1 hour = 30 degrees
    # 1 minute = 0.5 degrees, 1 second = 1/120 degrees
    # Offset: 12:00 = 0 degrees, so we subtract 12 hours worth
    
    total_hours = hours + minutes / 60.0 + seconds / 3600.0
    
    # 12:00 should map to 0, so we need to handle the wrap
    if total_hours >= 12:
        total_hours -= 12
    
    degrees = total_hours * 30.0  # 360 degrees / 12 hours = 30 degrees/hour
    
    return degrees


def _normalize_internal_external(value: Optional[str]) -> Optional[str]:
    """
    Normalize internal/external classification to consistent values.
    
    Args:
        value: Raw value from various schemas
    
    Returns:
        'Internal', 'External', or None
    """
    if value is None or pd.isna(value):
        return None
    
    value_str = str(value).strip().lower()
    
    if value_str in ("internal", "id", "yes", "i"):
        return "Internal"
    elif value_str in ("external", "od", "no", "e"):
        return "External"
    else:
        return None


def _compute_upstream_weld_abs(
    abs_distance: pd.Series,
    rel_to_upstream: pd.Series
) -> pd.Series:
    """
    Compute absolute distance to upstream weld.
    
    Args:
        abs_distance: Absolute distance (log distance) in feet
        rel_to_upstream: Relative distance to upstream weld in feet
    
    Returns:
        Series with upstream weld absolute distances
    
    Note:
        If rel_to_upstream is non-negative:
            upstream_weld_abs_ft = abs_distance_ft - rel_to_upstream_weld_ft
        If rel_to_upstream is negative:
            upstream_weld_abs_ft = abs_distance_ft + rel_to_upstream_weld_ft
            (which is abs_distance_ft - |rel_to_upstream_weld_ft|)
    """
    result = pd.Series(index=abs_distance.index, dtype=float)
    
    # Where rel_to_upstream is non-null
    valid_mask = rel_to_upstream.notna() & abs_distance.notna()
    
    # Apply the formula (works for both positive and negative rel_to_upstream)
    # Since the formula handles sign: abs_distance - rel_to_upstream for positive,
    # and abs_distance + (negative) = abs_distance - |value| for negative
    result[valid_mask] = abs_distance[valid_mask] - rel_to_upstream[valid_mask].abs()
    
    return result


def extract_references(
    df: pd.DataFrame,
    config: PipelineConfig
) -> pd.DataFrame:
    """
    Extract reference point candidates from a normalized run.
    
    Reference points are fixed features that should appear in both runs
    and can be used as anchors for distance correction.
    
    Args:
        df: Normalized DataFrame
        config: Pipeline configuration with reference_event_types
    
    Returns:
        DataFrame containing only reference point rows with valid positions
    """
    # Event type matches reference event types (case-insensitive partial match)
    ref_types_lower = [t.lower() for t in config.reference_event_types]
    
    def is_reference_event(event_type: str) -> bool:
        if pd.isna(event_type):
            return False
        event_lower = str(event_type).lower()
        return any(ref in event_lower for ref in ref_types_lower)
    
    event_mask = df["event_type"].apply(is_reference_event)
    
    # Also include rows with valid joint_number and rel_to_upstream_weld_ft
    joint_mask = df["joint_number"].notna() & df["rel_to_upstream_weld_ft"].notna()
    
    # Combined mask
    ref_mask = event_mask | joint_mask
    
    # Filter to rows with valid upstream_weld_abs_ft for matching
    valid_position_mask = df["upstream_weld_abs_ft"].notna()
    
    refs = df[ref_mask & valid_position_mask].copy()
    
    return refs


# TODO: Add support for custom column mappings via configuration
# TODO: Add data quality checks and reporting
