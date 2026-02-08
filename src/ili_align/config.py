"""
Configuration dataclasses for the ILI alignment pipeline.

All tunable parameters are centralized here for easy modification
and to enable different matching strategies.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PipelineConfig:
    """
    Configuration for the ILI alignment pipeline.
    
    Attributes:
        run1_year: Schema year for run1 ('2007', '2015', '2022')
        run2_year: Schema year for run2 ('2007', '2015', '2022')
        delta_years: Time difference between runs in years (for growth calculation)
        ref_match_window_ft: Maximum distance (ft) for reference point matching
        dist_tol_ft: Distance tolerance (ft) for anomaly candidate generation
        clock_tol_deg: Clock position tolerance (degrees) for anomaly matching
        joint_tol: Joint number tolerance for anomaly matching
        min_match_score: Minimum score threshold for confident matches
        min_score_margin: Minimum margin between best and second-best scores
        reference_event_types: Event types considered as reference points
        
        # Score weights for anomaly matching
        weight_distance: Weight for distance similarity component
        weight_clock: Weight for clock position similarity component
        weight_depth: Weight for depth similarity component
        weight_dimensions: Weight for length/width similarity component
    """
    
    # Run metadata
    run1_year: str
    run2_year: str
    delta_years: float
    
    # Reference matching parameters
    ref_match_window_ft: float = 50.0
    
    # Anomaly matching gates
    dist_tol_ft: float = 10.0
    clock_tol_deg: float = 30.0
    joint_tol: int = 1
    
    # Match quality thresholds
    min_match_score: float = 0.6
    min_score_margin: float = 0.1
    
    # Reference event types (fixed features)
    reference_event_types: List[str] = field(default_factory=lambda: [
        "Girth Weld",
        "Valve",
        "Tap",
        "Tee",
        "Bend",
        "Flange",
        "Support",
    ])
    
    # Score weights (should sum to 1.0)
    weight_distance: float = 0.4
    weight_clock: float = 0.25
    weight_depth: float = 0.2
    weight_dimensions: float = 0.15
    
    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        valid_years = {"2007", "2015", "2022"}
        if self.run1_year not in valid_years:
            raise ValueError(f"run1_year must be one of {valid_years}, got {self.run1_year}")
        if self.run2_year not in valid_years:
            raise ValueError(f"run2_year must be one of {valid_years}, got {self.run2_year}")
        if self.delta_years <= 0:
            raise ValueError(f"delta_years must be positive, got {self.delta_years}")


# Canonical column names used throughout the pipeline
CANONICAL_COLUMNS = [
    "run_year",
    "abs_distance_ft",
    "joint_number",
    "joint_length_ft",
    "wall_thickness_in",
    "rel_to_upstream_weld_ft",
    "rel_to_downstream_weld_ft",
    "event_type",
    "clock_time",
    "clock_degrees",
    "internal_external",
    "depth_percent",
    "length_in",
    "width_in",
    "comments",
    "row_id",
]


@dataclass
class MasterPipelineConfig:
    """
    Configuration for master-based ILI alignment pipeline.
    
    Uses 2022 as the master run for hub-and-spoke alignment.
    Matches girth welds first, then applies per-span warping.
    
    Attributes:
        master_year: The master run year (default: 2022)
        source_years: List of source years to align to master
        delta_years_map: Map of (source_year, master_year) -> years between runs
        
        # Girth weld matching
        weld_match_window_ft: Max distance for weld matching
        
        # Within-joint anomaly matching (all tunable)
        within_joint_dist_gate_ft: Axial proximity gate after warping
        clock_gate_deg: Clock position gate in degrees
        require_id_od_match: Require internal/external agreement when available
        neighbor_joint_tolerance: Allow matching in neighboring joints
        
        # Scoring weights
        weight_axial: Weight for axial proximity
        weight_clock: Weight for clock proximity
        weight_morphology: Weight for depth/length/width similarity
        
        # Match thresholds
        min_match_score: Minimum score for confident match
        min_score_margin: Minimum margin for uncertainty classification
    """
    
    # Master run configuration
    master_year: str = "2022"
    source_years: List[str] = field(default_factory=lambda: ["2007", "2015"])
    delta_years_map: dict = field(default_factory=lambda: {
        ("2007", "2022"): 15,
        ("2015", "2022"): 7,
        ("2007", "2015"): 8,
    })
    
    # Girth weld matching parameters
    weld_match_window_ft: float = 30.0
    
    # Within-joint matching gates (TUNABLE)
    within_joint_dist_gate_ft: float = 5.0  # Tune based on weld match residuals
    clock_gate_deg: float = 30.0  # Tighten for dents, loosen for corrosion
    require_id_od_match: bool = True  # Require ID/OD agreement when available
    neighbor_joint_tolerance: int = 1  # Allow matching in neighboring joints
    
    # Scoring weights (should sum to 1.0)
    weight_axial: float = 0.35
    weight_clock: float = 0.25
    weight_side: float = 0.15  # ID/OD agreement bonus
    weight_morphology: float = 0.25  # Depth, length, width similarity
    
    # Match quality thresholds
    min_match_score: float = 0.6
    min_score_margin: float = 0.1
    
    def get_delta_years(self, source_year: str) -> float:
        """Get delta years between source and master."""
        key = (source_year, self.master_year)
        if key in self.delta_years_map:
            return self.delta_years_map[key]
        raise ValueError(f"No delta_years defined for {key}")


# TODO: Add alternative configuration presets for different matching strategies
# E.g., AggressiveMatchConfig, ConservativeMatchConfig
