"""
Industry Standards Scoring Module.

Implements calculations per:
- ASME B31.8S / B31G Modified: ERF (Estimated Repair Factor)
- NACE SP0502: Severity classification
- API 1163: Data quality validation
"""

import math
from typing import Optional, Dict, Tuple, List
from enum import Enum
from dataclasses import dataclass
import pandas as pd
import numpy as np


class Severity(str, Enum):
    """NACE SP0502 severity classification."""
    MINOR = "Minor"
    MODERATE = "Moderate"
    SEVERE = "Severe"


class Priority(str, Enum):
    """Remediation priority per ASME B31.8S."""
    IMMEDIATE = "Immediate"
    SCHEDULED = "Scheduled"
    MONITORED = "Monitored"


@dataclass
class PipeProperties:
    """Pipeline properties for ERF calculation."""
    diameter_in: float  # Outer diameter in inches
    wall_thickness_in: float  # Nominal wall thickness in inches
    smys_psi: float = 52000  # Specified Minimum Yield Strength (psi)
    maop_psi: float = 720  # Maximum Allowable Operating Pressure (psi)
    design_factor: float = 0.72  # ASME design factor (typically 0.72 for Class 1)


# === ASME B31G Modified Calculations ===

def calculate_m_factor(length_in: float, diameter_in: float, wall_thickness_in: float) -> float:
    """
    Calculate Folias bulging factor M per Modified B31G.
    
    M = sqrt(1 + 0.6275*(L²/Dt) - 0.003375*(L⁴/D²t²))
    
    For L²/Dt ≤ 50:
        M = sqrt(1 + 0.6275*(L²/Dt) - 0.003375*(L⁴/D²t²))
    For L²/Dt > 50:
        M = 0.032*(L²/Dt) + 3.3
    """
    L = length_in
    D = diameter_in
    t = wall_thickness_in
    
    L2_Dt = (L ** 2) / (D * t)
    
    if L2_Dt <= 50:
        M = math.sqrt(1 + 0.6275 * L2_Dt - 0.003375 * (L2_Dt ** 2))
    else:
        M = 0.032 * L2_Dt + 3.3
    
    return max(M, 1.0)  # M should never be less than 1


def calculate_failure_pressure(
    depth_in: float,
    length_in: float,
    pipe: PipeProperties,
) -> float:
    """
    Calculate failure pressure using Modified B31G method.
    
    P_f = (2 * t * SMYS / D) * (1 - 0.85*(d/t)) / (1 - 0.85*(d/t)/M)
    
    Returns:
        Estimated failure pressure in psi
    """
    d = depth_in
    t = pipe.wall_thickness_in
    D = pipe.diameter_in
    SMYS = pipe.smys_psi
    
    # Calculate M factor
    M = calculate_m_factor(length_in, D, t)
    
    # Calculate d/t ratio
    d_over_t = d / t
    
    # Avoid division by zero for deep defects
    denominator = 1 - (0.85 * d_over_t / M)
    if denominator <= 0:
        return 0.0  # Defect too deep, rupture likely
    
    # Calculate failure pressure
    P_f = (2 * t * SMYS / D) * (1 - 0.85 * d_over_t) / denominator
    
    return max(P_f, 0.0)


def calculate_rsf(
    depth_in: float,
    length_in: float,
    pipe: PipeProperties,
) -> float:
    """
    Calculate Remaining Strength Factor (RSF).
    
    RSF = P_failure / P_design
    
    Returns:
        RSF value (1.0 = no degradation, lower = more severe)
    """
    P_f = calculate_failure_pressure(depth_in, length_in, pipe)
    
    # Design pressure (burst pressure for undamaged pipe)
    P_design = (2 * pipe.wall_thickness_in * pipe.smys_psi) / pipe.diameter_in
    
    if P_design <= 0:
        return 0.0
    
    return P_f / P_design


def calculate_erf(
    depth_in: float,
    length_in: float,
    pipe: PipeProperties,
) -> float:
    """
    Calculate Estimated Repair Factor (ERF) per ASME B31.8S.
    
    ERF = MAOP / P_safe
    
    Where P_safe = P_failure / safety_factor (typically 1.39)
    
    ERF < 1.0: Safe to operate
    ERF ≥ 1.0: Repair required
    
    Returns:
        ERF value
    """
    safety_factor = 1.39  # Typical ASME safety factor
    
    P_f = calculate_failure_pressure(depth_in, length_in, pipe)
    
    if P_f <= 0:
        return float('inf')  # Defect too severe
    
    P_safe = P_f / safety_factor
    
    if P_safe <= 0:
        return float('inf')
    
    return pipe.maop_psi / P_safe


def calculate_safe_pressure(
    depth_in: float,
    length_in: float,
    pipe: PipeProperties,
    safety_factor: float = 1.39,
) -> float:
    """
    Calculate safe operating pressure for an anomaly.
    
    Returns:
        Safe operating pressure in psi
    """
    P_f = calculate_failure_pressure(depth_in, length_in, pipe)
    return P_f / safety_factor


# === NACE SP0502 Classification ===

def classify_severity(depth_percent: float) -> Severity:
    """
    Classify anomaly severity per NACE SP0502 guidelines.
    
    Args:
        depth_percent: Depth as percentage of wall thickness
    
    Returns:
        Severity classification
    """
    if depth_percent < 20:
        return Severity.MINOR
    elif depth_percent <= 40:
        return Severity.MODERATE
    else:
        return Severity.SEVERE


def get_severity_score(depth_percent: float) -> float:
    """
    Get numeric severity score (0-1 scale).
    
    0.0-0.33: Minor
    0.33-0.67: Moderate
    0.67-1.0: Severe
    """
    if depth_percent <= 0:
        return 0.0
    elif depth_percent >= 80:
        return 1.0
    else:
        return min(depth_percent / 80.0, 1.0)


# === Priority Ranking (ASME B31.8S) ===

def get_priority_ranking(
    erf: float,
    severity: Severity,
    growth_rate: Optional[float] = None,
) -> Priority:
    """
    Determine remediation priority per ASME B31.8S.
    
    Args:
        erf: Estimated Repair Factor
        severity: NACE severity classification
        growth_rate: Annual depth growth rate (%/year), if available
    
    Returns:
        Priority ranking
    """
    # Immediate repair if ERF >= 1.0 or severe with high growth
    if erf >= 1.0:
        return Priority.IMMEDIATE
    
    if severity == Severity.SEVERE:
        if growth_rate is not None and growth_rate > 2.0:
            return Priority.IMMEDIATE
        return Priority.SCHEDULED
    
    if severity == Severity.MODERATE:
        if growth_rate is not None and growth_rate > 3.0:
            return Priority.SCHEDULED
        return Priority.MONITORED
    
    # Minor severity
    return Priority.MONITORED


def calculate_remaining_life(
    current_depth_percent: float,
    growth_rate_per_year: float,
    critical_depth_percent: float = 80.0,
) -> Optional[float]:
    """
    Calculate estimated remaining life in years.
    
    Args:
        current_depth_percent: Current depth as % of wall
        growth_rate_per_year: Annual growth rate in %/year
        critical_depth_percent: Depth threshold requiring repair (default 80%)
    
    Returns:
        Estimated years until critical depth, or None if already critical
    """
    if growth_rate_per_year <= 0:
        return None  # Not growing, infinite life
    
    remaining_capacity = critical_depth_percent - current_depth_percent
    
    if remaining_capacity <= 0:
        return 0.0  # Already at or past critical
    
    return remaining_capacity / growth_rate_per_year


def get_reassessment_interval(
    remaining_life_years: Optional[float],
    is_hca: bool = False,
    max_interval_years: float = 10.0,
) -> float:
    """
    Calculate recommended reassessment interval per PHMSA 49 CFR 192.
    
    Args:
        remaining_life_years: Calculated remaining life
        is_hca: Whether segment is in High Consequence Area
        max_interval_years: Maximum allowed interval (default 10 per PHMSA)
    
    Returns:
        Recommended reassessment interval in years
    """
    # PHMSA max interval is 10 years (126 months ≈ 10.5 years)
    phmsa_max = 10.0
    
    # HCA areas have stricter requirements
    if is_hca:
        phmsa_max = 7.0
    
    if remaining_life_years is None or remaining_life_years > phmsa_max * 2:
        return min(max_interval_years, phmsa_max)
    
    # Use half of remaining life, but respect minimums
    recommended = remaining_life_years / 2.0
    
    return max(1.0, min(recommended, phmsa_max))


# === API 1163 Data Quality ===

def validate_data_quality(df: pd.DataFrame, required_fields: List[str]) -> Dict:
    """
    Validate ILI data quality per API 1163 requirements.
    
    API 1163 requires data loss not exceeding 3% of coverage area.
    
    Returns:
        Dictionary with validation results
    """
    total_rows = len(df)
    
    if total_rows == 0:
        return {
            "valid": False,
            "total_rows": 0,
            "data_loss_percent": 100.0,
            "missing_fields": required_fields,
            "issues": ["No data present"],
        }
    
    issues = []
    missing_counts = {}
    
    for field in required_fields:
        if field not in df.columns:
            missing_counts[field] = total_rows
            issues.append(f"Field '{field}' not present in data")
        else:
            missing = df[field].isna().sum()
            if missing > 0:
                missing_counts[field] = missing
                pct = (missing / total_rows) * 100
                if pct > 3.0:
                    issues.append(f"Field '{field}' has {pct:.1f}% missing (exceeds 3% threshold)")
    
    # Overall data loss
    total_missing = sum(missing_counts.values())
    total_cells = total_rows * len(required_fields)
    data_loss_percent = (total_missing / total_cells) * 100 if total_cells > 0 else 0
    
    return {
        "valid": data_loss_percent <= 3.0 and len(issues) == 0,
        "total_rows": total_rows,
        "data_loss_percent": data_loss_percent,
        "missing_counts": missing_counts,
        "issues": issues,
    }


def generate_verification_checklist(
    run_info: Dict,
) -> List[Dict]:
    """
    Generate API 1163 verification checklist items.
    
    Returns:
        List of checklist items with status
    """
    checklist = [
        {
            "item": "ILI tool type documented",
            "required": True,
            "status": "tool_type" in run_info,
        },
        {
            "item": "Run date recorded",
            "required": True,
            "status": "run_date" in run_info,
        },
        {
            "item": "Pipeline diameter verified",
            "required": True,
            "status": "diameter_in" in run_info,
        },
        {
            "item": "Wall thickness documented",
            "required": True,
            "status": "wall_thickness_in" in run_info,
        },
        {
            "item": "Data coverage ≥97%",
            "required": True,
            "status": run_info.get("data_coverage_pct", 0) >= 97,
        },
        {
            "item": "Vendor calibration records available",
            "required": True,
            "status": run_info.get("calibration_verified", False),
        },
        {
            "item": "Anomaly count within expected range",
            "required": False,
            "status": run_info.get("anomaly_count_verified", True),
        },
    ]
    
    return checklist


# === Batch Processing ===

def enrich_anomalies_with_industry_scores(
    df: pd.DataFrame,
    pipe: PipeProperties,
) -> pd.DataFrame:
    """
    Add industry-standard scores to anomaly DataFrame.
    
    Adds columns:
    - erf: Estimated Repair Factor
    - safe_pressure_psi: Safe operating pressure
    - severity: NACE SP0502 classification
    - priority: ASME B31.8S priority ranking
    - remaining_life_years: Estimated time until critical
    - reassessment_interval_years: Recommended next assessment
    
    Returns:
        DataFrame with additional columns
    """
    result = df.copy()
    
    # Initialize new columns
    result["erf"] = np.nan
    result["safe_pressure_psi"] = np.nan
    result["severity"] = None
    result["priority"] = None
    result["remaining_life_years"] = np.nan
    result["reassessment_interval_years"] = np.nan
    
    for idx, row in result.iterrows():
        depth_percent = row.get("depth_percent")
        length_in = row.get("length_in")
        growth_rate = row.get("depth_rate_per_year")
        
        if pd.isna(depth_percent):
            continue
        
        # Calculate depth in inches
        depth_in = (depth_percent / 100.0) * pipe.wall_thickness_in
        
        # Default length if not available
        if pd.isna(length_in) or length_in <= 0:
            length_in = 1.0  # Conservative 1 inch default
        
        # ERF and safe pressure
        erf = calculate_erf(depth_in, length_in, pipe)
        safe_p = calculate_safe_pressure(depth_in, length_in, pipe)
        
        result.at[idx, "erf"] = erf if erf != float('inf') else 999.9
        result.at[idx, "safe_pressure_psi"] = safe_p
        
        # Severity classification
        severity = classify_severity(depth_percent)
        result.at[idx, "severity"] = severity.value
        
        # Remaining life
        if pd.notna(growth_rate) and growth_rate > 0:
            remaining = calculate_remaining_life(depth_percent, growth_rate)
            result.at[idx, "remaining_life_years"] = remaining
            
            # Reassessment interval
            interval = get_reassessment_interval(remaining)
            result.at[idx, "reassessment_interval_years"] = interval
        
        # Priority ranking
        priority = get_priority_ranking(
            erf if erf != float('inf') else 999.9,
            severity,
            growth_rate if pd.notna(growth_rate) else None
        )
        result.at[idx, "priority"] = priority.value
    
    return result
