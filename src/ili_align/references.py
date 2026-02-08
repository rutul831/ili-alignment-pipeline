"""
Reference point matching for ILI run alignment.

Matches fixed features (welds, valves, taps, etc.) between two runs
to create anchor points for distance correction.
"""

from typing import List, Tuple, Optional
from dataclasses import dataclass

import pandas as pd
import numpy as np

from .config import PipelineConfig


@dataclass
class ReferenceMatch:
    """A matched pair of reference points between two runs."""
    anchor_id: int
    run1_anchor_abs_ft: float
    run2_anchor_abs_ft: float
    anchor_type: str
    match_quality: float  # 0.0 to 1.0


def match_references_simple(
    run1_refs: pd.DataFrame,
    run2_refs: pd.DataFrame,
    config: PipelineConfig
) -> pd.DataFrame:
    """
    Match reference points between two runs using nearest neighbor matching.
    
    This is the simple baseline strategy that:
    1. Sorts both reference sets by upstream_weld_abs_ft
    2. For each run2 reference, finds the nearest run1 reference within the window
    3. Enforces monotonic matching (indices never decrease)
    
    Args:
        run1_refs: Reference points from run1 (normalized format)
        run2_refs: Reference points from run2 (normalized format)
        config: Pipeline configuration with ref_match_window_ft
    
    Returns:
        DataFrame with columns: anchor_id, run1_anchor_abs_ft, run2_anchor_abs_ft,
                               anchor_type, match_quality
    
    Examples:
        >>> anchors = match_references_simple(run1_refs, run2_refs, config)
        >>> print(f"Matched {len(anchors)} reference points")
    """
    if run1_refs.empty or run2_refs.empty:
        return _empty_anchors_df()
    
    # Sort by upstream weld absolute distance
    r1 = run1_refs.sort_values("upstream_weld_abs_ft").reset_index(drop=True)
    r2 = run2_refs.sort_values("upstream_weld_abs_ft").reset_index(drop=True)
    
    window = config.ref_match_window_ft
    
    matches: List[ReferenceMatch] = []
    last_matched_r1_idx = -1  # For monotonic constraint
    
    for r2_idx, r2_row in r2.iterrows():
        r2_dist = r2_row["upstream_weld_abs_ft"]
        r2_type = r2_row.get("event_type", "Unknown")
        
        best_match_idx = None
        best_match_dist = None
        best_distance_diff = float("inf")
        
        # Search run1 for nearest match within window
        for r1_idx, r1_row in r1.iterrows():
            # Monotonic constraint: only consider indices after last match
            if r1_idx <= last_matched_r1_idx:
                continue
            
            r1_dist = r1_row["upstream_weld_abs_ft"]
            distance_diff = abs(r2_dist - r1_dist)
            
            # Check if within window
            if distance_diff <= window:
                # Optional: Check event type match for better quality
                r1_type = r1_row.get("event_type", "Unknown")
                
                # Prefer closer distances
                if distance_diff < best_distance_diff:
                    best_match_idx = r1_idx
                    best_match_dist = r1_dist
                    best_distance_diff = distance_diff
            
            # If we've gone too far past r2_dist, stop searching
            if r1_dist > r2_dist + window:
                break
        
        # If we found a match, add it
        if best_match_idx is not None:
            # Calculate match quality (1.0 = perfect match, decreases with distance)
            quality = max(0.0, 1.0 - best_distance_diff / window)
            
            # Determine anchor type (prefer run1's event type)
            r1_type = r1.loc[best_match_idx, "event_type"]
            anchor_type = r1_type if pd.notna(r1_type) else r2_type
            
            matches.append(ReferenceMatch(
                anchor_id=len(matches),
                run1_anchor_abs_ft=best_match_dist,
                run2_anchor_abs_ft=r2_dist,
                anchor_type=str(anchor_type) if pd.notna(anchor_type) else "Reference",
                match_quality=quality,
            ))
            
            last_matched_r1_idx = best_match_idx
    
    # Convert to DataFrame
    if not matches:
        return _empty_anchors_df()
    
    anchors_df = pd.DataFrame([
        {
            "anchor_id": m.anchor_id,
            "run1_anchor_abs_ft": m.run1_anchor_abs_ft,
            "run2_anchor_abs_ft": m.run2_anchor_abs_ft,
            "anchor_type": m.anchor_type,
            "match_quality": m.match_quality,
        }
        for m in matches
    ])
    
    return anchors_df


def _empty_anchors_df() -> pd.DataFrame:
    """Create an empty anchors DataFrame with correct columns."""
    return pd.DataFrame(columns=[
        "anchor_id",
        "run1_anchor_abs_ft",
        "run2_anchor_abs_ft",
        "anchor_type",
        "match_quality",
    ])


# TODO: Implement alternative matching strategies:
# - Joint-based matching: Match by joint number when available
# - Type-aware matching: Prioritize matching same event types
# - Multi-pass matching: Coarse initial match, then refine
# - DTW (Dynamic Time Warping) for sequence alignment

def match_references_by_joint(
    run1_refs: pd.DataFrame,
    run2_refs: pd.DataFrame,
    config: PipelineConfig
) -> pd.DataFrame:
    """
    Match reference points by joint number.
    
    Alternative strategy that uses joint numbers as the primary matching key.
    Falls back to distance-based matching for unmatched references.
    
    TODO: Implement this alternative strategy
    """
    raise NotImplementedError("Joint-based matching not yet implemented")
