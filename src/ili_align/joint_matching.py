"""
Within-joint probabilistic anomaly matching.

Matches anomalies only within the same or neighboring joints using
probabilistic scoring on axial proximity, clock, side, and morphology.
"""

from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

import pandas as pd
import numpy as np

from .config import MasterPipelineConfig


@dataclass
class JointMatchCandidate:
    """A candidate anomaly match within a joint group."""
    source_row_id: str
    master_row_id: str
    score: float
    axial_delta_ft: float
    clock_delta_deg: Optional[float]
    depth_delta_pct: Optional[float]
    length_delta_in: Optional[float]
    width_delta_in: Optional[float]
    side_match: Optional[bool]
    joint_delta: int


def _circular_diff(deg1: float, deg2: float) -> float:
    """Compute circular difference between two angles (0 to 180)."""
    if np.isnan(deg1) or np.isnan(deg2):
        return np.nan
    diff = abs(deg1 - deg2) % 360
    return min(diff, 360 - diff)


def passes_joint_gates(
    source_anom: pd.Series,
    master_anom: pd.Series,
    config: MasterPipelineConfig
) -> Tuple[bool, Dict[str, Any]]:
    """
    Check if two anomalies pass within-joint matching gates.
    
    Gates:
    1. Same or neighboring joint (within neighbor_joint_tolerance)
    2. Axial proximity within within_joint_dist_gate_ft (after warping)
    3. Clock proximity within clock_gate_deg (if both present)
    4. ID/OD must match (if require_id_od_match and both known)
    
    Args:
        source_anom: Anomaly from source run (with warped positions)
        master_anom: Anomaly from master run
        config: Pipeline configuration
    
    Returns:
        Tuple of (passes_all_gates, gate_details)
    """
    details = {}
    
    # Gate 1: Joint proximity
    src_joint = source_anom.get("joint_id")
    mst_joint = master_anom.get("joint_id")
    
    if pd.notna(src_joint) and pd.notna(mst_joint):
        joint_delta = abs(int(src_joint) - int(mst_joint))
        details["joint_delta"] = joint_delta
        
        if joint_delta > config.neighbor_joint_tolerance:
            return False, {"reason": "joint_too_far", **details}
    else:
        details["joint_delta"] = None
    
    # Gate 2: Axial proximity (using warped chainage)
    src_pos = source_anom.get("warped_within_joint_ft")
    mst_pos = master_anom.get("within_joint_ft")
    
    # Fallback to warped chainage difference if within-joint not available
    if pd.isna(src_pos) or pd.isna(mst_pos):
        src_pos = source_anom.get("warped_chainage_ft")
        mst_pos = master_anom.get("abs_distance_ft")
    
    if pd.isna(src_pos) or pd.isna(mst_pos):
        return False, {"reason": "missing_position"}
    
    axial_delta = abs(src_pos - mst_pos)
    details["axial_delta_ft"] = axial_delta
    
    if axial_delta > config.within_joint_dist_gate_ft:
        return False, {"reason": "axial_too_far", **details}
    
    # Gate 3: Clock proximity
    src_clock = source_anom.get("clock_degrees")
    mst_clock = master_anom.get("clock_degrees")
    
    if pd.notna(src_clock) and pd.notna(mst_clock):
        clock_delta = _circular_diff(src_clock, mst_clock)
        details["clock_delta_deg"] = clock_delta
        
        if clock_delta > config.clock_gate_deg:
            return False, {"reason": "clock_mismatch", **details}
    else:
        details["clock_delta_deg"] = None
    
    # Gate 4: ID/OD match
    src_side = source_anom.get("internal_external")
    mst_side = master_anom.get("internal_external")
    
    if config.require_id_od_match and pd.notna(src_side) and pd.notna(mst_side):
        side_match = src_side == mst_side
        details["side_match"] = side_match
        
        if not side_match:
            return False, {"reason": "side_mismatch", **details}
    else:
        details["side_match"] = None
    
    return True, details


def score_probabilistic(
    source_anom: pd.Series,
    master_anom: pd.Series,
    config: MasterPipelineConfig
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute probabilistic match score between two anomalies.
    
    Score components:
    1. Axial proximity (weight_axial)
    2. Clock proximity (weight_clock)
    3. ID/OD agreement bonus (weight_side)
    4. Morphology similarity (weight_morphology): depth, length, width
    
    Args:
        source_anom: Anomaly from source run
        master_anom: Anomaly from master run
        config: Pipeline configuration
    
    Returns:
        Tuple of (score 0.0-1.0, component_details)
    """
    components = {}
    weighted_sum = 0.0
    total_weight = 0.0
    
    # Axial proximity score
    src_pos = source_anom.get("warped_within_joint_ft")
    mst_pos = master_anom.get("within_joint_ft")
    
    if pd.isna(src_pos) or pd.isna(mst_pos):
        src_pos = source_anom.get("warped_chainage_ft")
        mst_pos = master_anom.get("abs_distance_ft")
    
    if pd.notna(src_pos) and pd.notna(mst_pos):
        axial_delta = abs(src_pos - mst_pos)
        axial_score = max(0.0, 1.0 - axial_delta / config.within_joint_dist_gate_ft)
        components["axial_score"] = axial_score
        components["axial_delta_ft"] = axial_delta
        weighted_sum += config.weight_axial * axial_score
        total_weight += config.weight_axial
    
    # Clock proximity score
    src_clock = source_anom.get("clock_degrees")
    mst_clock = master_anom.get("clock_degrees")
    
    if pd.notna(src_clock) and pd.notna(mst_clock):
        clock_delta = _circular_diff(src_clock, mst_clock)
        clock_score = max(0.0, 1.0 - clock_delta / config.clock_gate_deg)
        components["clock_score"] = clock_score
        components["clock_delta_deg"] = clock_delta
        weighted_sum += config.weight_clock * clock_score
        total_weight += config.weight_clock
    
    # Side match bonus
    src_side = source_anom.get("internal_external")
    mst_side = master_anom.get("internal_external")
    
    if pd.notna(src_side) and pd.notna(mst_side):
        side_match = src_side == mst_side
        side_score = 1.0 if side_match else 0.0
        components["side_score"] = side_score
        components["side_match"] = side_match
        weighted_sum += config.weight_side * side_score
        total_weight += config.weight_side
    
    # Morphology similarity (depth, length, width)
    morph_scores = []
    
    src_depth = source_anom.get("depth_percent")
    mst_depth = master_anom.get("depth_percent")
    if pd.notna(src_depth) and pd.notna(mst_depth):
        depth_delta = src_depth - mst_depth  # Signed for growth
        depth_score = max(0.0, 1.0 - abs(depth_delta) / 50.0)
        morph_scores.append(depth_score)
        components["depth_delta_pct"] = depth_delta
    
    src_length = source_anom.get("length_in")
    mst_length = master_anom.get("length_in")
    if pd.notna(src_length) and pd.notna(mst_length):
        length_delta = src_length - mst_length
        length_score = max(0.0, 1.0 - abs(length_delta) / 10.0)
        morph_scores.append(length_score)
        components["length_delta_in"] = length_delta
    
    src_width = source_anom.get("width_in")
    mst_width = master_anom.get("width_in")
    if pd.notna(src_width) and pd.notna(mst_width):
        width_delta = src_width - mst_width
        width_score = max(0.0, 1.0 - abs(width_delta) / 10.0)
        morph_scores.append(width_score)
        components["width_delta_in"] = width_delta
    
    if morph_scores:
        morph_avg = sum(morph_scores) / len(morph_scores)
        components["morphology_score"] = morph_avg
        weighted_sum += config.weight_morphology * morph_avg
        total_weight += config.weight_morphology
    
    # Final score
    if total_weight > 0:
        final_score = weighted_sum / total_weight
    else:
        final_score = 0.0
    
    return final_score, components


def match_within_joints(
    source_anomalies: pd.DataFrame,
    master_anomalies: pd.DataFrame,
    config: MasterPipelineConfig
) -> pd.DataFrame:
    """
    Match anomalies within same/neighboring joints using probabilistic scoring.
    
    Args:
        source_anomalies: Anomalies from source run (with warped positions)
        master_anomalies: Anomalies from master run
        config: Pipeline configuration
    
    Returns:
        DataFrame with matched pairs and scores
    """
    if source_anomalies.empty or master_anomalies.empty:
        return _empty_joint_matches_df()
    
    # Group by joint for efficient matching
    candidates: List[JointMatchCandidate] = []
    
    # Get unique joints from both runs
    src_joints = set(source_anomalies["joint_id"].dropna().astype(int))
    mst_joints = set(master_anomalies["joint_id"].dropna().astype(int))
    
    # For each source anomaly, find candidates in same/neighboring joints
    for _, src_row in source_anomalies.iterrows():
        src_joint = src_row.get("joint_id")
        
        # Determine candidate master joints
        if pd.notna(src_joint):
            src_joint = int(src_joint)
            candidate_joints = {
                src_joint + d 
                for d in range(-config.neighbor_joint_tolerance, config.neighbor_joint_tolerance + 1)
            }
            mst_subset = master_anomalies[
                master_anomalies["joint_id"].apply(
                    lambda j: int(j) in candidate_joints if pd.notna(j) else False
                )
            ]
        else:
            # No joint ID - match against all (less efficient)
            mst_subset = master_anomalies
        
        for _, mst_row in mst_subset.iterrows():
            passes, gate_details = passes_joint_gates(src_row, mst_row, config)
            
            if passes:
                score, score_details = score_probabilistic(src_row, mst_row, config)
                
                candidates.append(JointMatchCandidate(
                    source_row_id=src_row["row_id"],
                    master_row_id=mst_row["row_id"],
                    score=score,
                    axial_delta_ft=gate_details.get("axial_delta_ft", 0.0),
                    clock_delta_deg=score_details.get("clock_delta_deg"),
                    depth_delta_pct=score_details.get("depth_delta_pct"),
                    length_delta_in=score_details.get("length_delta_in"),
                    width_delta_in=score_details.get("width_delta_in"),
                    side_match=gate_details.get("side_match"),
                    joint_delta=gate_details.get("joint_delta", 0) or 0,
                ))
    
    if not candidates:
        return _empty_joint_matches_df()
    
    # Sort by score descending
    candidates.sort(key=lambda c: c.score, reverse=True)
    
    # Greedy one-to-one assignment
    matched_src = set()
    matched_mst = set()
    final_matches = []
    
    for cand in candidates:
        if cand.source_row_id in matched_src:
            continue
        if cand.master_row_id in matched_mst:
            continue
        
        final_matches.append(cand)
        matched_src.add(cand.source_row_id)
        matched_mst.add(cand.master_row_id)
    
    return pd.DataFrame([
        {
            "source_row_id": m.source_row_id,
            "master_row_id": m.master_row_id,
            "match_score": m.score,
            "axial_delta_ft": m.axial_delta_ft,
            "clock_delta_deg": m.clock_delta_deg,
            "depth_delta_pct": m.depth_delta_pct,
            "length_delta_in": m.length_delta_in,
            "width_delta_in": m.width_delta_in,
            "side_match": m.side_match,
            "joint_delta": m.joint_delta,
        }
        for m in final_matches
    ])


def _empty_joint_matches_df() -> pd.DataFrame:
    """Create empty joint matches DataFrame."""
    return pd.DataFrame(columns=[
        "source_row_id",
        "master_row_id",
        "match_score",
        "axial_delta_ft",
        "clock_delta_deg",
        "depth_delta_pct",
        "length_delta_in",
        "width_delta_in",
        "side_match",
        "joint_delta",
    ])


def classify_joint_matches(
    source_anomalies: pd.DataFrame,
    master_anomalies: pd.DataFrame,
    matches: pd.DataFrame,
    config: MasterPipelineConfig
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Classify anomalies into matched, new, missing, uncertain.
    
    Returns:
        Tuple of (matched, new, missing, uncertain) DataFrames
    """
    matched_src = set(matches["source_row_id"]) if not matches.empty else set()
    matched_mst = set(matches["master_row_id"]) if not matches.empty else set()
    
    # New: source anomalies not matched
    new_mask = ~source_anomalies["row_id"].isin(matched_src)
    new_anomalies = source_anomalies[new_mask].copy()
    new_anomalies["flag"] = "new"
    
    # Missing: master anomalies not matched
    missing_mask = ~master_anomalies["row_id"].isin(matched_mst)
    missing_anomalies = master_anomalies[missing_mask].copy()
    missing_anomalies["flag"] = "missing"
    
    # Uncertain: low-score matches
    if not matches.empty:
        uncertain_mask = matches["match_score"] < config.min_match_score
        uncertain = matches[uncertain_mask].copy()
        uncertain["flag"] = "uncertain"
        
        confident = matches[~uncertain_mask].copy()
        confident["flag"] = "matched"
    else:
        uncertain = _empty_joint_matches_df()
        uncertain["flag"] = pd.Series(dtype=str)
        confident = _empty_joint_matches_df()
        confident["flag"] = pd.Series(dtype=str)
    
    return confident, new_anomalies, missing_anomalies, uncertain
