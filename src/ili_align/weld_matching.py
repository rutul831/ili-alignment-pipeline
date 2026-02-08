"""
Girth weld matching between ILI runs.

Matches welds from source runs to the master (2022) run
to establish alignment anchors for distance warping.
"""

from typing import List, Tuple, Optional
from dataclasses import dataclass

import pandas as pd
import numpy as np

from .config import MasterPipelineConfig


@dataclass
class WeldMatch:
    """A matched pair of girth welds between source and master."""
    match_id: int
    source_weld_id: str
    master_weld_id: str
    source_chainage_ft: float
    master_chainage_ft: float
    source_joint_id: Optional[int]
    master_joint_id: Optional[int]
    quality: float  # 0.0 to 1.0


def match_girth_welds(
    source_welds: pd.DataFrame,
    master_welds: pd.DataFrame,
    config: MasterPipelineConfig
) -> pd.DataFrame:
    """
    Match girth welds from source run to master run.
    
    Uses joint ID + chainage proximity with monotonic constraint.
    
    Args:
        source_welds: Girth welds from source run (sorted by chainage)
        master_welds: Girth welds from master run (sorted by chainage)
        config: Pipeline configuration
    
    Returns:
        DataFrame with columns: match_id, source_weld_id, master_weld_id,
                               source_chainage_ft, master_chainage_ft,
                               source_joint_id, master_joint_id, quality
    """
    if source_welds.empty or master_welds.empty:
        return _empty_weld_matches_df()
    
    # Ensure sorted by chainage
    src = source_welds.sort_values("abs_distance_ft").reset_index(drop=True)
    mst = master_welds.sort_values("abs_distance_ft").reset_index(drop=True)
    
    window = config.weld_match_window_ft
    matches: List[WeldMatch] = []
    last_matched_mst_idx = -1  # Monotonic constraint
    
    for src_idx, src_row in src.iterrows():
        src_chainage = src_row["abs_distance_ft"]
        src_joint = src_row.get("joint_id")
        src_weld_id = src_row.get("row_id", f"src_{src_idx}")
        
        best_match_idx = None
        best_match_chainage = None
        best_match_joint = None
        best_quality = 0.0
        best_distance_diff = float("inf")
        
        for mst_idx, mst_row in mst.iterrows():
            # Monotonic constraint
            if mst_idx <= last_matched_mst_idx:
                continue
            
            mst_chainage = mst_row["abs_distance_ft"]
            mst_joint = mst_row.get("joint_id")
            mst_weld_id = mst_row.get("row_id", f"mst_{mst_idx}")
            
            distance_diff = abs(src_chainage - mst_chainage)
            
            # Check window
            if distance_diff > window:
                # If we've passed the window ahead, stop searching
                if mst_chainage > src_chainage + window:
                    break
                continue
            
            # Calculate quality score
            quality = _compute_weld_match_quality(
                src_chainage, mst_chainage,
                src_joint, mst_joint,
                window
            )
            
            # Prefer higher quality (considers joint match + distance)
            if quality > best_quality:
                best_match_idx = mst_idx
                best_match_chainage = mst_chainage
                best_match_joint = mst_joint
                best_quality = quality
                best_distance_diff = distance_diff
                best_mst_weld_id = mst_weld_id
        
        # Add match if found
        if best_match_idx is not None:
            matches.append(WeldMatch(
                match_id=len(matches),
                source_weld_id=str(src_weld_id),
                master_weld_id=str(best_mst_weld_id),
                source_chainage_ft=src_chainage,
                master_chainage_ft=best_match_chainage,
                source_joint_id=int(src_joint) if pd.notna(src_joint) else None,
                master_joint_id=int(best_match_joint) if pd.notna(best_match_joint) else None,
                quality=best_quality,
            ))
            last_matched_mst_idx = best_match_idx
    
    # Convert to DataFrame
    if not matches:
        return _empty_weld_matches_df()
    
    return pd.DataFrame([
        {
            "match_id": m.match_id,
            "source_weld_id": m.source_weld_id,
            "master_weld_id": m.master_weld_id,
            "source_chainage_ft": m.source_chainage_ft,
            "master_chainage_ft": m.master_chainage_ft,
            "source_joint_id": m.source_joint_id,
            "master_joint_id": m.master_joint_id,
            "quality": m.quality,
        }
        for m in matches
    ])


def _compute_weld_match_quality(
    src_chainage: float,
    mst_chainage: float,
    src_joint: Optional[int],
    mst_joint: Optional[int],
    window: float
) -> float:
    """
    Compute match quality score for a weld pair.
    
    Components:
    - Distance proximity (60% weight)
    - Joint ID match bonus (40% weight)
    """
    # Distance score: 1.0 at 0 diff, 0.0 at window
    dist_diff = abs(src_chainage - mst_chainage)
    dist_score = max(0.0, 1.0 - dist_diff / window)
    
    # Joint match bonus
    joint_score = 0.0
    if pd.notna(src_joint) and pd.notna(mst_joint):
        if src_joint == mst_joint:
            joint_score = 1.0
        elif abs(src_joint - mst_joint) == 1:
            joint_score = 0.5  # Adjacent joint
    
    # Weighted combination
    quality = 0.6 * dist_score + 0.4 * joint_score
    
    return quality


def _empty_weld_matches_df() -> pd.DataFrame:
    """Create empty weld matches DataFrame."""
    return pd.DataFrame(columns=[
        "match_id",
        "source_weld_id",
        "master_weld_id",
        "source_chainage_ft",
        "master_chainage_ft",
        "source_joint_id",
        "master_joint_id",
        "quality",
    ])


def get_weld_match_statistics(weld_matches: pd.DataFrame) -> dict:
    """
    Compute statistics about weld matching.
    
    Useful for tuning the within-joint distance gate.
    """
    if weld_matches.empty:
        return {"n_matches": 0}
    
    residuals = abs(
        weld_matches["source_chainage_ft"] - weld_matches["master_chainage_ft"]
    )
    
    return {
        "n_matches": len(weld_matches),
        "mean_residual_ft": float(residuals.mean()),
        "std_residual_ft": float(residuals.std()),
        "max_residual_ft": float(residuals.max()),
        "mean_quality": float(weld_matches["quality"].mean()),
        "joint_match_rate": float(
            (weld_matches["source_joint_id"] == weld_matches["master_joint_id"]).mean()
        ) if weld_matches["source_joint_id"].notna().any() else None,
    }
