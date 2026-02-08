"""
Transitive linking through the master run.

Links anomalies from different source years through their shared
matches to the 2022 master run.
"""

from typing import Dict, Optional, Set, Tuple
import pandas as pd
import numpy as np


def link_through_master(
    matches_2015_2022: pd.DataFrame,
    matches_2007_2022: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create transitive links between 2007 and 2015 through shared 2022 matches.
    
    If anomaly A from 2007 matches master anomaly M, and
    anomaly B from 2015 also matches master anomaly M,
    then A and B are transitively linked.
    
    Args:
        matches_2015_2022: Matches from 2015→2022 (source_row_id, master_row_id)
        matches_2007_2022: Matches from 2007→2022 (source_row_id, master_row_id)
    
    Returns:
        Unified anomaly table with columns:
        - master_row_id: 2022 anomaly ID (anchor)
        - anomaly_2007_id: 2007 anomaly ID (if matched)
        - anomaly_2015_id: 2015 anomaly ID (if matched)
        - linked: True if both 2007 and 2015 are linked
    """
    # Build master -> source mappings
    master_to_2015: Dict[str, str] = {}
    master_to_2007: Dict[str, str] = {}
    
    if not matches_2015_2022.empty:
        for _, row in matches_2015_2022.iterrows():
            master_to_2015[row["master_row_id"]] = row["source_row_id"]
    
    if not matches_2007_2022.empty:
        for _, row in matches_2007_2022.iterrows():
            master_to_2007[row["master_row_id"]] = row["source_row_id"]
    
    # Get all master IDs that have at least one match
    all_master_ids = set(master_to_2015.keys()) | set(master_to_2007.keys())
    
    if not all_master_ids:
        return pd.DataFrame(columns=[
            "master_row_id",
            "anomaly_2007_id",
            "anomaly_2015_id",
            "linked",
        ])
    
    # Build unified table
    rows = []
    for master_id in sorted(all_master_ids):
        anom_2007 = master_to_2007.get(master_id)
        anom_2015 = master_to_2015.get(master_id)
        
        rows.append({
            "master_row_id": master_id,
            "anomaly_2007_id": anom_2007,
            "anomaly_2015_id": anom_2015,
            "linked": anom_2007 is not None and anom_2015 is not None,
        })
    
    return pd.DataFrame(rows)


def get_three_way_matches(
    transitive_links: pd.DataFrame
) -> pd.DataFrame:
    """
    Get anomalies that are matched across all three years.
    
    Args:
        transitive_links: Output from link_through_master()
    
    Returns:
        DataFrame with only fully linked anomalies
    """
    return transitive_links[transitive_links["linked"]].copy()


def merge_growth_across_years(
    transitive_links: pd.DataFrame,
    matches_2007_2022: pd.DataFrame,
    matches_2015_2022: pd.DataFrame,
    delta_2007_2022: float,
    delta_2015_2022: float,
) -> pd.DataFrame:
    """
    Compute growth metrics across all time spans for linked anomalies.
    
    For anomalies matched across all three years, computes:
    - Growth 2007→2022 (direct)
    - Growth 2015→2022 (direct)
    - Growth 2007→2015 (derived)
    
    Args:
        transitive_links: Unified anomaly table
        matches_2007_2022: Full matches with deltas from 2007→2022
        matches_2015_2022: Full matches with deltas from 2015→2022
        delta_2007_2022: Years between 2007 and 2022
        delta_2015_2022: Years between 2015 and 2022
    
    Returns:
        DataFrame with multi-period growth rates
    """
    # Build lookup tables
    deltas_2007 = {}
    if not matches_2007_2022.empty:
        for _, row in matches_2007_2022.iterrows():
            deltas_2007[row["source_row_id"]] = {
                "depth_delta": row.get("depth_delta_pct"),
                "length_delta": row.get("length_delta_in"),
                "width_delta": row.get("width_delta_in"),
            }
    
    deltas_2015 = {}
    if not matches_2015_2022.empty:
        for _, row in matches_2015_2022.iterrows():
            deltas_2015[row["source_row_id"]] = {
                "depth_delta": row.get("depth_delta_pct"),
                "length_delta": row.get("length_delta_in"),
                "width_delta": row.get("width_delta_in"),
            }
    
    delta_2007_2015 = delta_2007_2022 - delta_2015_2022
    
    result_rows = []
    for _, link in transitive_links.iterrows():
        row_data = {
            "master_row_id": link["master_row_id"],
            "anomaly_2007_id": link["anomaly_2007_id"],
            "anomaly_2015_id": link["anomaly_2015_id"],
            "linked": link["linked"],
        }
        
        # Add 2007→2022 growth
        if pd.notna(link["anomaly_2007_id"]):
            d2007 = deltas_2007.get(link["anomaly_2007_id"], {})
            row_data["depth_growth_2007_2022"] = d2007.get("depth_delta")
            row_data["length_growth_2007_2022"] = d2007.get("length_delta")
            row_data["width_growth_2007_2022"] = d2007.get("width_delta")
            
            if d2007.get("depth_delta") is not None:
                row_data["depth_rate_2007_2022"] = d2007["depth_delta"] / delta_2007_2022
        
        # Add 2015→2022 growth
        if pd.notna(link["anomaly_2015_id"]):
            d2015 = deltas_2015.get(link["anomaly_2015_id"], {})
            row_data["depth_growth_2015_2022"] = d2015.get("depth_delta")
            row_data["length_growth_2015_2022"] = d2015.get("length_delta")
            row_data["width_growth_2015_2022"] = d2015.get("width_delta")
            
            if d2015.get("depth_delta") is not None:
                row_data["depth_rate_2015_2022"] = d2015["depth_delta"] / delta_2015_2022
        
        # Derived 2007→2015 growth (if both present)
        if link["linked"]:
            d2007 = deltas_2007.get(link["anomaly_2007_id"], {})
            d2015 = deltas_2015.get(link["anomaly_2015_id"], {})
            
            # 2022 - 2007 delta minus 2022 - 2015 delta = 2015 - 2007 delta
            # Actually: (val_2022 - val_2007) - (val_2022 - val_2015) = val_2015 - val_2007
            if d2007.get("depth_delta") is not None and d2015.get("depth_delta") is not None:
                growth_2007_2015 = d2007["depth_delta"] - d2015["depth_delta"]
                row_data["depth_growth_2007_2015"] = growth_2007_2015
                row_data["depth_rate_2007_2015"] = growth_2007_2015 / delta_2007_2015
        
        result_rows.append(row_data)
    
    return pd.DataFrame(result_rows)


def get_linking_statistics(transitive_links: pd.DataFrame) -> dict:
    """
    Compute statistics about transitive linking.
    """
    if transitive_links.empty:
        return {"n_master_matched": 0}
    
    n_total = len(transitive_links)
    n_has_2007 = transitive_links["anomaly_2007_id"].notna().sum()
    n_has_2015 = transitive_links["anomaly_2015_id"].notna().sum()
    n_linked = transitive_links["linked"].sum()
    
    return {
        "n_master_matched": n_total,
        "n_has_2007": int(n_has_2007),
        "n_has_2015": int(n_has_2015),
        "n_fully_linked": int(n_linked),
        "link_rate": float(n_linked / n_total) if n_total > 0 else 0.0,
    }
