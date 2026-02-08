"""
FastAPI REST API for ILI Alignment Pipeline.

Start with: uvicorn ili_align.api:app --reload --port 8000
"""

import uuid
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Any
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    AlignmentRequest, JobInfo, JobStatus, TechniqueType,
    AlignmentResult, MatchingStats, WeldMatchStats, GrowthStats,
    AnomalyList, AnomalyRecord, AnomalyFlag, AnomalyFilter,
    WeldMatchList, WeldMatchRecord,
    GrowthList, GrowthRecord,
)
from .config import PipelineConfig, MasterPipelineConfig
from .io import read_run
from .master_pipeline import run_master_pipeline
from .normalize import normalize_run, extract_references
from .references import match_references_simple
from .correction import apply_correction
from .matching import match_anomalies, classify_anomalies, filter_anomalies, generate_candidates
from .growth import compute_growth, get_growth_statistics


# Initialize FastAPI app
app = FastAPI(
    title="ILI Alignment API",
    description="REST API for aligning ILI inspection runs and matching anomalies",
    version="0.2.0",
)

# Enable CORS for dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job storage (replace with database for production)
jobs: Dict[str, Dict[str, Any]] = {}

# Thread pool for running pipelines
executor = ThreadPoolExecutor(max_workers=2)

# Temp directory for uploaded files
UPLOAD_DIR = Path("/tmp/ili_align_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def root():
    """API health check."""
    return {"status": "ok", "version": "0.2.0"}


@app.post("/align", response_model=JobInfo)
async def start_alignment(
    request: AlignmentRequest,
    background_tasks: BackgroundTasks,
    run1: UploadFile = File(...),
    run2: UploadFile = File(...),
    run1_sheet: Optional[str] = Query(None),
    run2_sheet: Optional[str] = Query(None),
):
    """
    Start an alignment job.
    
    Upload two ILI data files and specify alignment parameters.
    Returns a job ID to track progress.
    """
    job_id = str(uuid.uuid4())
    
    # Save uploaded files
    run1_path = UPLOAD_DIR / f"{job_id}_run1_{run1.filename}"
    run2_path = UPLOAD_DIR / f"{job_id}_run2_{run2.filename}"
    
    with open(run1_path, "wb") as f:
        f.write(await run1.read())
    with open(run2_path, "wb") as f:
        f.write(await run2.read())
    
    # Create job record
    jobs[job_id] = {
        "job_id": job_id,
        "status": JobStatus.pending,
        "created_at": datetime.now(),
        "completed_at": None,
        "technique": request.technique,
        "run1_year": request.run1_year,
        "run2_year": request.run2_year,
        "request": request,
        "run1_path": run1_path,
        "run2_path": run2_path,
        "run1_sheet": run1_sheet,
        "run2_sheet": run2_sheet,
        "results": None,
        "error": None,
    }
    
    # Run pipeline in background
    background_tasks.add_task(run_alignment_job, job_id)
    
    return JobInfo(
        job_id=job_id,
        status=JobStatus.pending,
        created_at=jobs[job_id]["created_at"],
        technique=request.technique,
        run1_year=request.run1_year,
        run2_year=request.run2_year,
    )


def run_alignment_job(job_id: str):
    """Execute alignment pipeline in background."""
    job = jobs.get(job_id)
    if not job:
        return
    
    job["status"] = JobStatus.running
    
    try:
        request = job["request"]
        
        if request.technique == TechniqueType.master:
            results = _run_master_technique(job)
        else:
            results = _run_simple_technique(job)
        
        job["results"] = results
        job["status"] = JobStatus.completed
        job["completed_at"] = datetime.now()
        
    except Exception as e:
        job["status"] = JobStatus.failed
        job["error"] = str(e)
        job["completed_at"] = datetime.now()


def _run_master_technique(job: Dict) -> Dict:
    """Run master-based alignment."""
    request = job["request"]
    
    config = MasterPipelineConfig(
        weld_match_window_ft=request.weld_window,
        within_joint_dist_gate_ft=request.within_joint_gate,
        clock_gate_deg=request.clock_gate,
        require_id_od_match=request.require_id_od,
    )
    config.delta_years_map[(request.run1_year, request.run2_year)] = request.delta_years
    config.delta_years_map[(request.run2_year, request.run1_year)] = request.delta_years
    
    results = run_master_pipeline(
        run1_path=job["run1_path"],
        run2_path=job["run2_path"],
        run1_year=request.run1_year,
        run2_year=request.run2_year,
        config=config,
        run1_sheet=job["run1_sheet"],
        run2_sheet=job["run2_sheet"],
        verbose=False,
    )
    
    return results


def _run_simple_technique(job: Dict) -> Dict:
    """Run simple alignment technique."""
    request = job["request"]
    
    config = PipelineConfig(
        run1_year=request.run1_year,
        run2_year=request.run2_year,
        delta_years=request.delta_years,
        ref_match_window_ft=request.ref_window,
        dist_tol_ft=request.dist_tol,
        clock_tol_deg=request.clock_gate,
    )
    
    # Read and normalize
    run1_raw = read_run(job["run1_path"], job["run1_sheet"])
    run2_raw = read_run(job["run2_path"], job["run2_sheet"])
    
    from .normalize import normalize_run, extract_references
    run1 = normalize_run(run1_raw, request.run1_year)
    run2 = normalize_run(run2_raw, request.run2_year)
    
    # Reference matching and correction
    run1_refs = extract_references(run1, config)
    run2_refs = extract_references(run2, config)
    anchors = match_references_simple(run1_refs, run2_refs, config)
    run2_corrected = apply_correction(run2, anchors)
    
    # Match anomalies
    matched_pairs = match_anomalies(run1, run2_corrected, config)
    run1_anoms = filter_anomalies(run1)
    run2_anoms = filter_anomalies(run2_corrected)
    candidates = generate_candidates(run1_anoms, run2_anoms, config)
    matched, new_anom, missing_anom, uncertain = classify_anomalies(
        run1, run2_corrected, matched_pairs, candidates, config
    )
    
    # Compute growth
    matched_with_growth = compute_growth(matched, run1, run2_corrected, request.delta_years)
    
    return {
        "source_year": request.run1_year,
        "master_year": request.run2_year,
        "delta_years": request.delta_years,
        "source_warped": run2_corrected,
        "master": run1,
        "weld_matches": anchors,
        "weld_stats": {"n_matches": len(anchors)},
        "matches": matched_with_growth,
        "new_anomalies": new_anom,
        "missing_anomalies": missing_anom,
        "uncertain_matches": uncertain,
    }


@app.get("/jobs/{job_id}", response_model=JobInfo)
def get_job_status(job_id: str):
    """Get status of an alignment job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return JobInfo(
        job_id=job["job_id"],
        status=job["status"],
        created_at=job["created_at"],
        completed_at=job["completed_at"],
        technique=job["technique"],
        run1_year=job["run1_year"],
        run2_year=job["run2_year"],
        error=job.get("error"),
    )


@app.get("/jobs/{job_id}/results", response_model=AlignmentResult)
def get_job_results(job_id: str):
    """Get complete results for a completed job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job["status"] != JobStatus.completed:
        raise HTTPException(status_code=400, detail=f"Job is {job['status']}")
    
    results = job["results"]
    
    # Build weld stats
    weld_stats = None
    if "weld_stats" in results and results["weld_stats"]:
        ws = results["weld_stats"]
        weld_stats = WeldMatchStats(
            n_matches=ws.get("n_matches", 0),
            mean_residual_ft=ws.get("mean_residual_ft"),
            std_residual_ft=ws.get("std_residual_ft"),
            max_residual_ft=ws.get("max_residual_ft"),
            mean_quality=ws.get("mean_quality"),
        )
    
    # Build matching stats
    matches_df = results.get("matches")
    new_df = results.get("new_anomalies")
    missing_df = results.get("missing_anomalies")
    uncertain_df = results.get("uncertain_matches")
    
    matching_stats = MatchingStats(
        matched_count=len(matches_df) if matches_df is not None else 0,
        new_count=len(new_df) if new_df is not None else 0,
        missing_count=len(missing_df) if missing_df is not None else 0,
        uncertain_count=len(uncertain_df) if uncertain_df is not None else 0,
        total_source_anomalies=0,
        total_master_anomalies=0,
    )
    
    # Build growth stats
    growth_stats = None
    if matches_df is not None and not matches_df.empty:
        gs = get_growth_statistics(matches_df)
        growth_stats = GrowthStats(
            depth_rate_mean=gs.get("depth_rate_mean"),
            depth_rate_std=gs.get("depth_rate_std"),
            depth_rate_min=gs.get("depth_rate_min"),
            depth_rate_max=gs.get("depth_rate_max"),
            growing_count=gs.get("depth_growing_count", 0),
            shrinking_count=gs.get("depth_shrinking_count", 0),
            stable_count=gs.get("depth_stable_count", 0),
        )
    
    return AlignmentResult(
        job=JobInfo(
            job_id=job["job_id"],
            status=job["status"],
            created_at=job["created_at"],
            completed_at=job["completed_at"],
            technique=job["technique"],
            run1_year=job["run1_year"],
            run2_year=job["run2_year"],
        ),
        weld_stats=weld_stats,
        matching_stats=matching_stats,
        growth_stats=growth_stats,
    )


@app.get("/jobs/{job_id}/anomalies", response_model=AnomalyList)
def get_anomalies(
    job_id: str,
    flag: Optional[AnomalyFlag] = None,
    min_score: Optional[float] = None,
    joint_id: Optional[int] = None,
    limit: int = Query(100, le=1000),
    offset: int = Query(0, ge=0),
):
    """Get anomalies from a completed job with optional filtering."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job["status"] != JobStatus.completed:
        raise HTTPException(status_code=400, detail=f"Job is {job['status']}")
    
    results = job["results"]
    items = []
    
    # Collect anomalies based on flag filter
    if flag is None or flag == AnomalyFlag.matched:
        matches = results.get("matches")
        if matches is not None and not matches.empty:
            for _, row in matches.iterrows():
                items.append(_row_to_anomaly_record(row, AnomalyFlag.matched))
    
    if flag is None or flag == AnomalyFlag.new:
        new_df = results.get("new_anomalies")
        if new_df is not None and not new_df.empty:
            for _, row in new_df.iterrows():
                items.append(_row_to_anomaly_record(row, AnomalyFlag.new))
    
    if flag is None or flag == AnomalyFlag.missing:
        missing_df = results.get("missing_anomalies")
        if missing_df is not None and not missing_df.empty:
            for _, row in missing_df.iterrows():
                items.append(_row_to_anomaly_record(row, AnomalyFlag.missing))
    
    if flag is None or flag == AnomalyFlag.uncertain:
        uncertain_df = results.get("uncertain_matches")
        if uncertain_df is not None and not uncertain_df.empty:
            for _, row in uncertain_df.iterrows():
                items.append(_row_to_anomaly_record(row, AnomalyFlag.uncertain))
    
    # Apply filters
    if min_score is not None:
        items = [i for i in items if i.match_score is not None and i.match_score >= min_score]
    if joint_id is not None:
        items = [i for i in items if i.joint_id == joint_id]
    
    total = len(items)
    items = items[offset:offset + limit]
    
    return AnomalyList(items=items, total=total, limit=limit, offset=offset)


def _row_to_anomaly_record(row, flag: AnomalyFlag) -> AnomalyRecord:
    """Convert DataFrame row to AnomalyRecord."""
    import pandas as pd
    
    def safe_get(key, default=None):
        val = row.get(key, default)
        if pd.isna(val):
            return default
        return val
    
    return AnomalyRecord(
        row_id=str(safe_get("row_id", safe_get("run1_row_id", safe_get("source_row_id", "")))),
        flag=flag,
        joint_id=int(safe_get("joint_id")) if safe_get("joint_id") else None,
        chainage_ft=safe_get("abs_distance_ft", safe_get("warped_chainage_ft")),
        clock_degrees=safe_get("clock_degrees"),
        depth_percent=safe_get("depth_percent"),
        length_in=safe_get("length_in"),
        width_in=safe_get("width_in"),
        internal_external=safe_get("internal_external"),
        match_id=str(safe_get("run2_row_id", safe_get("master_row_id"))),
        match_score=safe_get("match_score"),
        axial_delta_ft=safe_get("axial_delta_ft"),
        clock_delta_deg=safe_get("clock_delta_deg"),
        depth_growth=safe_get("depth_growth"),
        depth_rate_per_year=safe_get("depth_rate_per_year"),
    )


@app.get("/jobs/{job_id}/welds", response_model=WeldMatchList)
def get_weld_matches(job_id: str):
    """Get weld matches from a completed job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job["status"] != JobStatus.completed:
        raise HTTPException(status_code=400, detail=f"Job is {job['status']}")
    
    results = job["results"]
    weld_df = results.get("weld_matches")
    
    items = []
    if weld_df is not None and not weld_df.empty:
        for _, row in weld_df.iterrows():
            import pandas as pd
            items.append(WeldMatchRecord(
                match_id=int(row.get("match_id", 0)),
                source_weld_id=str(row.get("source_weld_id", row.get("run2_anchor_id", ""))),
                master_weld_id=str(row.get("master_weld_id", row.get("run1_anchor_id", ""))),
                source_chainage_ft=float(row.get("source_chainage_ft", row.get("run2_anchor_abs_ft", 0))),
                master_chainage_ft=float(row.get("master_chainage_ft", row.get("run1_anchor_abs_ft", 0))),
                source_joint_id=int(row["source_joint_id"]) if pd.notna(row.get("source_joint_id")) else None,
                master_joint_id=int(row["master_joint_id"]) if pd.notna(row.get("master_joint_id")) else None,
                quality=float(row.get("quality", row.get("match_quality", 0))),
                residual_ft=abs(
                    row.get("source_chainage_ft", row.get("run2_anchor_abs_ft", 0)) -
                    row.get("master_chainage_ft", row.get("run1_anchor_abs_ft", 0))
                ),
            ))
    
    ws = results.get("weld_stats", {})
    stats = WeldMatchStats(
        n_matches=ws.get("n_matches", len(items)),
        mean_residual_ft=ws.get("mean_residual_ft"),
        std_residual_ft=ws.get("std_residual_ft"),
        max_residual_ft=ws.get("max_residual_ft"),
        mean_quality=ws.get("mean_quality"),
    )
    
    return WeldMatchList(items=items, total=len(items), stats=stats)


@app.get("/jobs/{job_id}/growth", response_model=GrowthList)
def get_growth_data(job_id: str):
    """Get growth rate data from a completed job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job["status"] != JobStatus.completed:
        raise HTTPException(status_code=400, detail=f"Job is {job['status']}")
    
    results = job["results"]
    matches_df = results.get("matches")
    
    items = []
    if matches_df is not None and not matches_df.empty:
        import pandas as pd
        for _, row in matches_df.iterrows():
            items.append(GrowthRecord(
                source_row_id=str(row.get("run1_row_id", row.get("source_row_id", ""))),
                master_row_id=str(row.get("run2_row_id", row.get("master_row_id", ""))),
                depth_growth=row["depth_growth"] if pd.notna(row.get("depth_growth")) else None,
                depth_rate_per_year=row["depth_rate_per_year"] if pd.notna(row.get("depth_rate_per_year")) else None,
                length_growth=row["length_growth"] if pd.notna(row.get("length_growth")) else None,
                width_growth=row["width_growth"] if pd.notna(row.get("width_growth")) else None,
            ))
    
    gs = get_growth_statistics(matches_df) if matches_df is not None else {}
    stats = GrowthStats(
        depth_rate_mean=gs.get("depth_rate_mean"),
        depth_rate_std=gs.get("depth_rate_std"),
        depth_rate_min=gs.get("depth_rate_min"),
        depth_rate_max=gs.get("depth_rate_max"),
        growing_count=gs.get("depth_growing_count", 0),
        shrinking_count=gs.get("depth_shrinking_count", 0),
        stable_count=gs.get("depth_stable_count", 0),
    )
    
    return GrowthList(items=items, total=len(items), stats=stats)
