"""
Anomaly matching between ILI runs.

Generates candidates, computes match scores, and performs one-to-one assignment
to identify matched, new, and missing anomalies.
"""

from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

import pandas as pd
import numpy as np

from .config import PipelineConfig


@dataclass
class MatchCandidate:
    """A candidate match between two anomalies."""
    run2_row_id: str
    run1_row_id: str
    score: float
    distance_delta_ft: float
    clock_delta_deg: Optional[float]
    depth_delta_pct: Optional[float]
    length_delta_in: Optional[float]
    width_delta_in: Optional[float]


def is_anomaly(row: pd.Series) -> bool:
    """
    Determine if a row represents an anomaly.
    
    An anomaly is defined as a row where any of depth_percent, length_in,
    width_in is non-null, or internal_external is present.
    
    Args:
        row: A row from a normalized DataFrame
    
    Returns:
        True if the row is an anomaly, False otherwise
    """
    depth_present = pd.notna(row.get("depth_percent"))
    length_present = pd.notna(row.get("length_in"))
    width_present = pd.notna(row.get("width_in"))
    internal_external_present = pd.notna(row.get("internal_external"))
    
    return depth_present or length_present or width_present or internal_external_present


def filter_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter a DataFrame to only include anomaly rows.
    
    Args:
        df: Normalized DataFrame
    
    Returns:
        DataFrame containing only anomaly rows
    """
    mask = df.apply(is_anomaly, axis=1)
    return df[mask].copy()


def _circular_difference(deg1: float, deg2: float) -> float:
    """
    Calculate the circular difference between two angles in degrees.
    
    Returns the minimum angle between them (0 to 180 degrees).
    """
    if np.isnan(deg1) or np.isnan(deg2):
        return np.nan
    
    diff = abs(deg1 - deg2) % 360
    return min(diff, 360 - diff)


def passes_gates(
    anomaly_run2: pd.Series,
    anomaly_run1: pd.Series,
    config: PipelineConfig
) -> Tuple[bool, Dict[str, Any]]:
    """
    Check if two anomalies pass all matching gates.
    
    Gates:
    1. Distance within tolerance
    2. Clock position within tolerance (if both present)
    3. Internal/external must match (if both known)
    4. Joint number must match or be within tolerance (if both present)
    
    Args:
        anomaly_run2: Anomaly row from run2 (with corrected_distance_ft)
        anomaly_run1: Anomaly row from run1
        config: Pipeline configuration
    
    Returns:
        Tuple of (passes_all_gates, gate_details_dict)
    """
    details = {}
    
    # Gate 1: Distance
    r2_dist = anomaly_run2.get("corrected_distance_ft")
    r1_dist = anomaly_run1.get("abs_distance_ft")
    
    if pd.isna(r2_dist) or pd.isna(r1_dist):
        return False, {"reason": "missing_distance"}
    
    distance_diff = abs(r2_dist - r1_dist)
    details["distance_delta_ft"] = distance_diff
    
    if distance_diff > config.dist_tol_ft:
        return False, {"reason": "distance_too_far", **details}
    
    # Gate 2: Clock position (if both present)
    r2_clock = anomaly_run2.get("clock_degrees")
    r1_clock = anomaly_run1.get("clock_degrees")
    
    if pd.notna(r2_clock) and pd.notna(r1_clock):
        clock_diff = _circular_difference(r2_clock, r1_clock)
        details["clock_delta_deg"] = clock_diff
        
        if clock_diff > config.clock_tol_deg:
            return False, {"reason": "clock_mismatch", **details}
    else:
        details["clock_delta_deg"] = None
    
    # Gate 3: Internal/external (if both known)
    r2_ie = anomaly_run2.get("internal_external")
    r1_ie = anomaly_run1.get("internal_external")
    
    if pd.notna(r2_ie) and pd.notna(r1_ie):
        if r2_ie != r1_ie:
            return False, {"reason": "internal_external_mismatch", **details}
    
    # Gate 4: Joint number (if both present)
    r2_joint = anomaly_run2.get("joint_number")
    r1_joint = anomaly_run1.get("joint_number")
    
    if pd.notna(r2_joint) and pd.notna(r1_joint):
        joint_diff = abs(int(r2_joint) - int(r1_joint))
        details["joint_delta"] = joint_diff
        
        if joint_diff > config.joint_tol:
            return False, {"reason": "joint_mismatch", **details}
    
    return True, details


def score_candidate(
    anomaly_run2: pd.Series,
    anomaly_run1: pd.Series,
    config: PipelineConfig
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute a similarity score between two anomalies.
    
    Score components (weighted):
    1. Distance similarity (inverse of distance delta)
    2. Clock similarity (inverse of angular delta)
    3. Depth similarity (inverse of depth delta)
    4. Dimension similarity (inverse of length/width delta)
    
    Args:
        anomaly_run2: Anomaly row from run2
        anomaly_run1: Anomaly row from run1
        config: Pipeline configuration
    
    Returns:
        Tuple of (score from 0.0 to 1.0, component_scores_dict)
    """
    components = {}
    total_weight = 0.0
    weighted_sum = 0.0
    
    # Distance similarity
    r2_dist = anomaly_run2.get("corrected_distance_ft")
    r1_dist = anomaly_run1.get("abs_distance_ft")
    
    if pd.notna(r2_dist) and pd.notna(r1_dist):
        distance_diff = abs(r2_dist - r1_dist)
        # Normalize: 0 diff = 1.0, dist_tol diff = 0.0
        dist_score = max(0.0, 1.0 - distance_diff / config.dist_tol_ft)
        components["distance_score"] = dist_score
        components["distance_delta_ft"] = distance_diff
        weighted_sum += config.weight_distance * dist_score
        total_weight += config.weight_distance
    
    # Clock similarity
    r2_clock = anomaly_run2.get("clock_degrees")
    r1_clock = anomaly_run1.get("clock_degrees")
    
    if pd.notna(r2_clock) and pd.notna(r1_clock):
        clock_diff = _circular_difference(r2_clock, r1_clock)
        clock_score = max(0.0, 1.0 - clock_diff / config.clock_tol_deg)
        components["clock_score"] = clock_score
        components["clock_delta_deg"] = clock_diff
        weighted_sum += config.weight_clock * clock_score
        total_weight += config.weight_clock
    
    # Depth similarity
    r2_depth = anomaly_run2.get("depth_percent")
    r1_depth = anomaly_run1.get("depth_percent")
    
    if pd.notna(r2_depth) and pd.notna(r1_depth):
        depth_diff = abs(r2_depth - r1_depth)
        # Normalize: assume max reasonable diff is 50%
        depth_score = max(0.0, 1.0 - depth_diff / 50.0)
        components["depth_score"] = depth_score
        components["depth_delta_pct"] = r2_depth - r1_depth  # Signed delta
        weighted_sum += config.weight_depth * depth_score
        total_weight += config.weight_depth
    
    # Dimension similarity (length and width)
    r2_length = anomaly_run2.get("length_in")
    r1_length = anomaly_run1.get("length_in")
    r2_width = anomaly_run2.get("width_in")
    r1_width = anomaly_run1.get("width_in")
    
    dim_scores = []
    if pd.notna(r2_length) and pd.notna(r1_length):
        length_diff = abs(r2_length - r1_length)
        # Normalize: assume max reasonable diff is 10 inches
        length_score = max(0.0, 1.0 - length_diff / 10.0)
        dim_scores.append(length_score)
        components["length_delta_in"] = r2_length - r1_length
    
    if pd.notna(r2_width) and pd.notna(r1_width):
        width_diff = abs(r2_width - r1_width)
        width_score = max(0.0, 1.0 - width_diff / 10.0)
        dim_scores.append(width_score)
        components["width_delta_in"] = r2_width - r1_width
    
    if dim_scores:
        avg_dim_score = sum(dim_scores) / len(dim_scores)
        components["dimension_score"] = avg_dim_score
        weighted_sum += config.weight_dimensions * avg_dim_score
        total_weight += config.weight_dimensions
    
    # Calculate final score
    if total_weight > 0:
        final_score = weighted_sum / total_weight
    else:
        final_score = 0.0
    
    return final_score, components


def generate_candidates(
    run1_anomalies: pd.DataFrame,
    run2_anomalies: pd.DataFrame,
    config: PipelineConfig
) -> List[MatchCandidate]:
    """
    Generate all candidate matches between run1 and run2 anomalies.
    
    Args:
        run1_anomalies: Anomalies from run1
        run2_anomalies: Anomalies from run2 (with corrected_distance_ft)
        config: Pipeline configuration
    
    Returns:
        List of MatchCandidate objects for pairs that pass all gates
    """
    candidates = []
    
    for _, r2_row in run2_anomalies.iterrows():
        for _, r1_row in run1_anomalies.iterrows():
            passes, gate_details = passes_gates(r2_row, r1_row, config)
            
            if passes:
                score, score_details = score_candidate(r2_row, r1_row, config)
                
                candidate = MatchCandidate(
                    run2_row_id=r2_row["row_id"],
                    run1_row_id=r1_row["row_id"],
                    score=score,
                    distance_delta_ft=gate_details.get("distance_delta_ft", 0.0),
                    clock_delta_deg=score_details.get("clock_delta_deg"),
                    depth_delta_pct=score_details.get("depth_delta_pct"),
                    length_delta_in=score_details.get("length_delta_in"),
                    width_delta_in=score_details.get("width_delta_in"),
                )
                candidates.append(candidate)
    
    return candidates


def match_anomalies(
    run1: pd.DataFrame,
    run2: pd.DataFrame,
    config: PipelineConfig
) -> pd.DataFrame:
    """
    Match anomalies between two runs using greedy one-to-one assignment.
    
    Args:
        run1: Normalized run1 DataFrame
        run2: Normalized run2 DataFrame (with corrected_distance_ft)
        config: Pipeline configuration
    
    Returns:
        DataFrame with matched pairs and their scores/deltas
    """
    # Filter to anomalies only
    run1_anomalies = filter_anomalies(run1)
    run2_anomalies = filter_anomalies(run2)
    
    if run1_anomalies.empty or run2_anomalies.empty:
        return _empty_matched_pairs_df()
    
    # Generate all candidates
    candidates = generate_candidates(run1_anomalies, run2_anomalies, config)
    
    if not candidates:
        return _empty_matched_pairs_df()
    
    # Sort by score descending
    candidates.sort(key=lambda c: c.score, reverse=True)
    
    # Greedy one-to-one assignment
    matched_run2_ids = set()
    matched_run1_ids = set()
    final_matches = []
    
    for candidate in candidates:
        if candidate.run2_row_id in matched_run2_ids:
            continue
        if candidate.run1_row_id in matched_run1_ids:
            continue
        
        final_matches.append(candidate)
        matched_run2_ids.add(candidate.run2_row_id)
        matched_run1_ids.add(candidate.run1_row_id)
    
    # Convert to DataFrame
    matched_pairs = pd.DataFrame([
        {
            "run2_row_id": m.run2_row_id,
            "run1_row_id": m.run1_row_id,
            "match_score": m.score,
            "distance_delta_ft": m.distance_delta_ft,
            "clock_delta_deg": m.clock_delta_deg,
            "depth_delta_pct": m.depth_delta_pct,
            "length_delta_in": m.length_delta_in,
            "width_delta_in": m.width_delta_in,
        }
        for m in final_matches
    ])
    
    return matched_pairs


def _empty_matched_pairs_df() -> pd.DataFrame:
    """Create an empty matched pairs DataFrame with correct columns."""
    return pd.DataFrame(columns=[
        "run2_row_id",
        "run1_row_id",
        "match_score",
        "distance_delta_ft",
        "clock_delta_deg",
        "depth_delta_pct",
        "length_delta_in",
        "width_delta_in",
    ])


def classify_anomalies(
    run1: pd.DataFrame,
    run2: pd.DataFrame,
    matched_pairs: pd.DataFrame,
    candidates: Optional[List[MatchCandidate]],
    config: PipelineConfig
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Classify anomalies into matched, new, missing, and uncertain categories.
    
    Args:
        run1: Normalized run1 DataFrame
        run2: Normalized run2 DataFrame
        matched_pairs: DataFrame of matched pairs
        candidates: Optional list of all candidates (for uncertainty calculation)
        config: Pipeline configuration
    
    Returns:
        Tuple of (matched_df, new_df, missing_df, uncertain_df)
    """
    run1_anomalies = filter_anomalies(run1)
    run2_anomalies = filter_anomalies(run2)
    
    matched_run2_ids = set(matched_pairs["run2_row_id"]) if not matched_pairs.empty else set()
    matched_run1_ids = set(matched_pairs["run1_row_id"]) if not matched_pairs.empty else set()
    
    # Identify new anomalies (run2 not matched)
    new_mask = ~run2_anomalies["row_id"].isin(matched_run2_ids)
    new_anomalies = run2_anomalies[new_mask].copy()
    new_anomalies["flag"] = "new"
    
    # Identify missing anomalies (run1 not matched)
    missing_mask = ~run1_anomalies["row_id"].isin(matched_run1_ids)
    missing_anomalies = run1_anomalies[missing_mask].copy()
    missing_anomalies["flag"] = "missing"
    
    # Identify uncertain matches
    uncertain_mask = matched_pairs["match_score"] < config.min_match_score
    
    # TODO: Also check score margin between best and second-best
    # This requires the full candidates list which is more complex
    
    uncertain_pairs = matched_pairs[uncertain_mask].copy()
    uncertain_pairs["flag"] = "uncertain"
    
    confident_pairs = matched_pairs[~uncertain_mask].copy()
    confident_pairs["flag"] = "matched"
    
    return confident_pairs, new_anomalies, missing_anomalies, uncertain_pairs


# TODO: Implement alternative matching strategies:
# - Hungarian algorithm for optimal assignment
# - Multiple constraint optimization
# - Machine learning-based scoring
