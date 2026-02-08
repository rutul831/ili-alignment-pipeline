"""
Pydantic schemas for the ILI Alignment API.

Defines request/response models for all API endpoints.
"""

from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime
from pydantic import BaseModel, Field


class TechniqueType(str, Enum):
    """Alignment technique selection."""
    simple = "simple"
    master = "master"


class JobStatus(str, Enum):
    """Job execution status."""
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class AnomalyFlag(str, Enum):
    """Anomaly classification flag."""
    matched = "matched"
    new = "new"
    missing = "missing"
    uncertain = "uncertain"


# === Request Models ===

class AlignmentRequest(BaseModel):
    """Request to start an alignment job."""
    run1_year: str = Field(..., description="Schema year for run1", pattern="^(2007|2015|2022)$")
    run2_year: str = Field(..., description="Schema year for run2", pattern="^(2007|2015|2022)$")
    delta_years: float = Field(..., gt=0, description="Time between runs in years")
    technique: TechniqueType = TechniqueType.master
    
    # Technique-specific parameters
    weld_window: float = Field(30.0, description="Weld matching window (ft)")
    within_joint_gate: float = Field(5.0, description="Within-joint distance gate (ft)")
    clock_gate: float = Field(30.0, description="Clock position gate (deg)")
    require_id_od: bool = Field(True, description="Require ID/OD match")
    
    # Simple technique parameters
    ref_window: float = Field(50.0, description="Reference window (ft)")
    dist_tol: float = Field(10.0, description="Distance tolerance (ft)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "run1_year": "2015",
                "run2_year": "2022",
                "delta_years": 7,
                "technique": "master",
                "within_joint_gate": 5.0,
                "clock_gate": 30.0
            }
        }


class AnomalyFilter(BaseModel):
    """Filter parameters for anomaly queries."""
    flag: Optional[AnomalyFlag] = None
    min_score: Optional[float] = None
    max_score: Optional[float] = None
    joint_id: Optional[int] = None
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None
    limit: int = Field(100, le=1000)
    offset: int = Field(0, ge=0)


# === Response Models ===

class JobInfo(BaseModel):
    """Basic job information."""
    job_id: str
    status: JobStatus
    created_at: datetime
    completed_at: Optional[datetime] = None
    technique: TechniqueType
    run1_year: str
    run2_year: str
    error: Optional[str] = None


class WeldMatchStats(BaseModel):
    """Weld matching statistics."""
    n_matches: int
    mean_residual_ft: Optional[float] = None
    std_residual_ft: Optional[float] = None
    max_residual_ft: Optional[float] = None
    mean_quality: Optional[float] = None


class MatchingStats(BaseModel):
    """Anomaly matching statistics."""
    matched_count: int
    new_count: int
    missing_count: int
    uncertain_count: int
    total_source_anomalies: int
    total_master_anomalies: int
    match_rate: Optional[float] = None


class GrowthStats(BaseModel):
    """Growth rate statistics."""
    depth_rate_mean: Optional[float] = None
    depth_rate_std: Optional[float] = None
    depth_rate_min: Optional[float] = None
    depth_rate_max: Optional[float] = None
    growing_count: int = 0
    shrinking_count: int = 0
    stable_count: int = 0


class AlignmentResult(BaseModel):
    """Complete alignment results summary."""
    job: JobInfo
    weld_stats: Optional[WeldMatchStats] = None
    matching_stats: MatchingStats
    growth_stats: Optional[GrowthStats] = None
    config: Dict[str, Any] = {}


class AnomalyRecord(BaseModel):
    """Single anomaly record."""
    row_id: str
    flag: AnomalyFlag
    joint_id: Optional[int] = None
    chainage_ft: Optional[float] = None
    clock_degrees: Optional[float] = None
    depth_percent: Optional[float] = None
    length_in: Optional[float] = None
    width_in: Optional[float] = None
    internal_external: Optional[str] = None
    
    # Match info (if matched)
    match_id: Optional[str] = None
    match_score: Optional[float] = None
    axial_delta_ft: Optional[float] = None
    clock_delta_deg: Optional[float] = None
    
    # Growth info (if matched)
    depth_growth: Optional[float] = None
    depth_rate_per_year: Optional[float] = None


class AnomalyList(BaseModel):
    """Paginated list of anomalies."""
    items: List[AnomalyRecord]
    total: int
    limit: int
    offset: int


class WeldMatchRecord(BaseModel):
    """Single weld match record."""
    match_id: int
    source_weld_id: str
    master_weld_id: str
    source_chainage_ft: float
    master_chainage_ft: float
    source_joint_id: Optional[int] = None
    master_joint_id: Optional[int] = None
    quality: float
    residual_ft: Optional[float] = None


class WeldMatchList(BaseModel):
    """List of weld matches."""
    items: List[WeldMatchRecord]
    total: int
    stats: WeldMatchStats


class GrowthRecord(BaseModel):
    """Growth data for a matched anomaly."""
    source_row_id: str
    master_row_id: str
    depth_growth: Optional[float] = None
    depth_rate_per_year: Optional[float] = None
    length_growth: Optional[float] = None
    width_growth: Optional[float] = None


class GrowthList(BaseModel):
    """List of growth records."""
    items: List[GrowthRecord]
    total: int
    stats: GrowthStats
