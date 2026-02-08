"""
Streamlit Dashboard for ILI Alignment Pipeline.

Run with: streamlit run src/ili_align/dashboard.py
"""

import os
import sys
import tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from ili_align.config import MasterPipelineConfig, PipelineConfig
from ili_align.io import read_run
from ili_align.master_pipeline import run_master_pipeline
from ili_align.normalize import normalize_run, extract_references
from ili_align.references import match_references_simple
from ili_align.correction import apply_correction
from ili_align.matching import match_anomalies, classify_anomalies, filter_anomalies, generate_candidates
from ili_align.growth import compute_growth, get_growth_statistics

# Page config
st.set_page_config(
    page_title="ILI Alignment Dashboard",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS - minimal to avoid theme conflicts
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main dashboard entry point."""
    # Initialize session state FIRST before any other operations
    if "results" not in st.session_state:
        st.session_state.results = None
    if "run_complete" not in st.session_state:
        st.session_state.run_complete = False
    if "page" not in st.session_state:
        st.session_state.page = "📤 Upload & Configure"
    
    st.sidebar.title("🔧 ILI Alignment")
    
    # Show status indicator in sidebar
    if st.session_state.run_complete:
        st.sidebar.success("✅ Results available")
    
    # Navigation - use session state to remember page
    page_options = ["📤 Upload & Configure", "📊 Alignment Overview", "🔍 Anomaly Explorer", 
         "📈 Growth Analysis", "📋 Compliance Report", "⚙️ Settings"]
    
    # Find index of current page
    current_idx = page_options.index(st.session_state.page) if st.session_state.page in page_options else 0
    
    page = st.sidebar.radio(
        "Navigation",
        page_options,
        index=current_idx,
        key="nav_radio"
    )
    
    # Update session state page
    st.session_state.page = page
    
    # Route to pages
    if page == "📤 Upload & Configure":
        page_upload()
    elif page == "📊 Alignment Overview":
        page_overview()
    elif page == "🔍 Anomaly Explorer":
        page_anomaly_explorer()
    elif page == "📈 Growth Analysis":
        page_growth_analysis()
    elif page == "📋 Compliance Report":
        page_compliance_report()
    elif page == "⚙️ Settings":
        page_settings()


def page_upload():
    """Upload and configure alignment job."""
    st.header("📤 Upload & Configure")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Run 1 (Earlier)")
        run1_file = st.file_uploader("Upload Run 1 file", type=["xlsx", "csv"], key="run1")
        run1_year = st.selectbox("Run 1 Year", ["2007", "2015", "2022"], index=1, key="run1_year")
        run1_sheet = st.text_input("Sheet name (Excel only)", value="", key="run1_sheet")
    
    with col2:
        st.subheader("Run 2 (Later / Master)")
        run2_file = st.file_uploader("Upload Run 2 file", type=["xlsx", "csv"], key="run2")
        run2_year = st.selectbox("Run 2 Year", ["2007", "2015", "2022"], index=2, key="run2_year")
        run2_sheet = st.text_input("Sheet name (Excel only)", value="", key="run2_sheet")
    
    st.divider()
    
    # Parameters
    st.subheader("⚙️ Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        technique = st.selectbox("Technique", ["master", "simple"], index=0)
        delta_years = st.number_input("Delta Years", min_value=0.1, value=7.0, step=0.5)
    
    with col2:
        weld_window = st.slider("Weld Match Window (ft)", 10.0, 100.0, 30.0, 5.0)
        within_joint_gate = st.slider("Within-Joint Gate (ft)", 1.0, 20.0, 5.0, 0.5)
    
    with col3:
        clock_gate = st.slider("Clock Gate (deg)", 10.0, 90.0, 30.0, 5.0)
        require_id_od = st.checkbox("Require ID/OD Match", value=True)
    
    st.divider()
    
    # Run button
    if st.button("🚀 Run Alignment", type="primary", use_container_width=True):
        if run1_file is None or run2_file is None:
            st.error("Please upload both files")
            return
        
        with st.spinner("Running alignment pipeline..."):
            try:
                # Save uploaded files temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{run1_file.name}") as f1:
                    f1.write(run1_file.getvalue())
                    run1_path = Path(f1.name)
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{run2_file.name}") as f2:
                    f2.write(run2_file.getvalue())
                    run2_path = Path(f2.name)
                
                # Run pipeline
                if technique == "master":
                    config = MasterPipelineConfig(
                        weld_match_window_ft=weld_window,
                        within_joint_dist_gate_ft=within_joint_gate,
                        clock_gate_deg=clock_gate,
                        require_id_od_match=require_id_od,
                    )
                    config.delta_years_map[(run1_year, run2_year)] = delta_years
                    config.delta_years_map[(run2_year, run1_year)] = delta_years
                    
                    results = run_master_pipeline(
                        run1_path=run1_path,
                        run2_path=run2_path,
                        run1_year=run1_year,
                        run2_year=run2_year,
                        config=config,
                        run1_sheet=run1_sheet if run1_sheet else None,
                        run2_sheet=run2_sheet if run2_sheet else None,
                        verbose=False,
                    )
                else:
                    results = _run_simple_pipeline(
                        run1_path, run2_path, run1_year, run2_year,
                        delta_years, weld_window, within_joint_gate, clock_gate,
                        run1_sheet, run2_sheet
                    )
                
                st.session_state.results = results
                st.session_state.run_complete = True
                st.session_state.technique = technique
                
                # Cleanup temp files
                os.unlink(run1_path)
                os.unlink(run2_path)
                
                st.success("✅ Alignment complete!")
                st.balloons()
                
                # Show quick summary
                matches = results.get("matches")
                st.info(f"Matched: {len(matches) if matches is not None else 0} anomalies")
                
                # Navigation button to go to Overview
                if st.button("📊 View Results", type="primary", use_container_width=True):
                    st.session_state.page = "📊 Alignment Overview"
                    st.rerun()
                
            except Exception as e:
                st.error(f"Error: {e}")
                import traceback
                st.code(traceback.format_exc())


def _run_simple_pipeline(run1_path, run2_path, run1_year, run2_year,
                         delta_years, ref_window, dist_tol, clock_tol,
                         run1_sheet, run2_sheet):
    """Run simple alignment technique."""
    config = PipelineConfig(
        run1_year=run1_year,
        run2_year=run2_year,
        delta_years=delta_years,
        ref_match_window_ft=ref_window,
        dist_tol_ft=dist_tol,
        clock_tol_deg=clock_tol,
    )
    
    run1_raw = read_run(run1_path, run1_sheet if run1_sheet else None)
    run2_raw = read_run(run2_path, run2_sheet if run2_sheet else None)
    
    run1 = normalize_run(run1_raw, run1_year)
    run2 = normalize_run(run2_raw, run2_year)
    
    run1_refs = extract_references(run1, config)
    run2_refs = extract_references(run2, config)
    anchors = match_references_simple(run1_refs, run2_refs, config)
    run2_corrected = apply_correction(run2, anchors)
    
    matched_pairs = match_anomalies(run1, run2_corrected, config)
    run1_anoms = filter_anomalies(run1)
    run2_anoms = filter_anomalies(run2_corrected)
    candidates = generate_candidates(run1_anoms, run2_anoms, config)
    matched, new_anom, missing_anom, uncertain = classify_anomalies(
        run1, run2_corrected, matched_pairs, candidates, config
    )
    matched_with_growth = compute_growth(matched, run1, run2_corrected, delta_years)
    
    return {
        "source_year": run1_year,
        "master_year": run2_year,
        "delta_years": delta_years,
        "source_warped": run2_corrected,
        "master": run1,
        "weld_matches": anchors,
        "weld_stats": {"n_matches": len(anchors)},
        "matches": matched_with_growth,
        "new_anomalies": new_anom,
        "missing_anomalies": missing_anom,
        "uncertain_matches": uncertain,
    }


def page_overview():
    """Alignment overview with statistics."""
    st.header("📊 Alignment Overview")
    
    # Check if results exist
    if not st.session_state.get("run_complete", False) or st.session_state.get("results") is None:
        st.info("No alignment results yet. Go to Upload & Configure to run an alignment.")
        if st.button("Go to Upload"):
            st.session_state.page = "📤 Upload & Configure"
            st.rerun()
        return
    
    results = st.session_state.results
    
    # Debug: confirm results were loaded
    st.caption(f"Results from: {results.get('source_year', '?')} → {results.get('master_year', '?')}")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    matches = results.get("matches")
    new_anom = results.get("new_anomalies")
    missing_anom = results.get("missing_anomalies")
    uncertain = results.get("uncertain_matches")
    weld_stats = results.get("weld_stats", {})
    
    with col1:
        st.metric("✅ Matched", len(matches) if matches is not None else 0)
    with col2:
        st.metric("🆕 New", len(new_anom) if new_anom is not None else 0)
    with col3:
        st.metric("❌ Missing", len(missing_anom) if missing_anom is not None else 0)
    with col4:
        st.metric("❓ Uncertain", len(uncertain) if uncertain is not None else 0)
    
    st.divider()
    
    # Weld matching stats
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔩 Weld Matching")
        st.metric("Welds Matched", weld_stats.get("n_matches", 0))
        if weld_stats.get("mean_residual_ft"):
            st.metric("Mean Residual", f"{weld_stats['mean_residual_ft']:.2f} ft")
        if weld_stats.get("mean_quality"):
            st.metric("Mean Quality", f"{weld_stats['mean_quality']:.2%}")
    
    with col2:
        st.subheader("📈 Match Score Distribution")
        if matches is not None and not matches.empty and "match_score" in matches.columns:
            import plotly.express as px
            scores = matches["match_score"].dropna()
            if len(scores) > 0:
                fig = px.histogram(scores, nbins=20, 
                                   labels={"value": "Match Score", "count": "Count"},
                                   title="Match Score Distribution")
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No match scores available")
        else:
            st.info("No match data available")
    
    st.divider()
    
    # Residual distribution (for weld matches)
    st.subheader("📊 Weld Match Residuals")
    weld_df = results.get("weld_matches")
    if weld_df is not None and not weld_df.empty:
        if "source_chainage_ft" in weld_df.columns and "master_chainage_ft" in weld_df.columns:
            residuals = abs(weld_df["source_chainage_ft"] - weld_df["master_chainage_ft"])
            import plotly.express as px
            fig = px.histogram(residuals, nbins=30,
                               labels={"value": "Residual (ft)", "count": "Count"},
                               title="Weld Match Residual Distribution")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No weld match data available")


def page_anomaly_explorer():
    """Interactive anomaly explorer with filtering."""
    st.header("🔍 Anomaly Explorer")
    
    if not st.session_state.run_complete:
        st.info("No alignment results yet. Go to Upload & Configure to run an alignment.")
        return
    
    results = st.session_state.results
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        filter_type = st.selectbox(
            "Filter by Type",
            ["All", "Matched", "New", "Missing", "Uncertain"]
        )
    
    with col2:
        min_score = st.slider("Min Match Score", 0.0, 1.0, 0.0, 0.05)
    
    with col3:
        search_joint = st.number_input("Filter by Joint ID", min_value=0, value=0, step=1)
    
    # Collect anomalies
    all_data = []
    
    if filter_type in ["All", "Matched"]:
        matches = results.get("matches")
        if matches is not None and not matches.empty:
            matches_copy = matches.copy()
            matches_copy["flag"] = "matched"
            all_data.append(matches_copy)
    
    if filter_type in ["All", "New"]:
        new_anom = results.get("new_anomalies")
        if new_anom is not None and not new_anom.empty:
            new_copy = new_anom.copy()
            new_copy["flag"] = "new"
            all_data.append(new_copy)
    
    if filter_type in ["All", "Missing"]:
        missing_anom = results.get("missing_anomalies")
        if missing_anom is not None and not missing_anom.empty:
            missing_copy = missing_anom.copy()
            missing_copy["flag"] = "missing"
            all_data.append(missing_copy)
    
    if filter_type in ["All", "Uncertain"]:
        uncertain = results.get("uncertain_matches")
        if uncertain is not None and not uncertain.empty:
            uncertain_copy = uncertain.copy()
            uncertain_copy["flag"] = "uncertain"
            all_data.append(uncertain_copy)
    
    if all_data:
        df = pd.concat(all_data, ignore_index=True)
        
        # Apply filters
        if min_score > 0 and "match_score" in df.columns:
            df = df[df["match_score"].fillna(0) >= min_score]
        
        if search_joint > 0 and "joint_id" in df.columns:
            df = df[df["joint_id"] == search_joint]
        
        # Display columns
        display_cols = ["flag", "row_id", "joint_id", "abs_distance_ft", "clock_degrees",
                        "depth_percent", "length_in", "width_in", "internal_external"]
        if "match_score" in df.columns:
            display_cols.append("match_score")
        if "depth_growth" in df.columns:
            display_cols.append("depth_growth")
        
        available_cols = [c for c in display_cols if c in df.columns]
        
        st.dataframe(df[available_cols], use_container_width=True, height=500)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            "📥 Download CSV",
            csv,
            "anomalies.csv",
            "text/csv",
            use_container_width=True
        )
    else:
        st.info("No anomalies match the current filter")


def page_growth_analysis():
    """Growth rate analysis and charts."""
    st.header("📈 Growth Analysis")
    
    if not st.session_state.run_complete:
        st.info("No alignment results yet. Go to Upload & Configure to run an alignment.")
        return
    
    results = st.session_state.results
    matches = results.get("matches")
    
    if matches is None or matches.empty:
        st.info("No matched anomalies for growth analysis")
        return
    
    # Growth statistics
    growth_stats = get_growth_statistics(matches)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Growing", growth_stats.get("depth_growing_count", 0))
    with col2:
        st.metric("Stable", growth_stats.get("depth_stable_count", 0))
    with col3:
        st.metric("Shrinking", growth_stats.get("depth_shrinking_count", 0))
    
    st.divider()
    
    # Depth growth histogram
    st.subheader("Depth Growth Rate Distribution")
    if "depth_rate_per_year" in matches.columns:
        rates = matches["depth_rate_per_year"].dropna()
        if len(rates) > 0:
            import plotly.express as px
            fig = px.histogram(rates, nbins=30,
                               labels={"value": "Depth Rate (%/year)", "count": "Count"},
                               title="Depth Growth Rate Distribution")
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
            
            # Summary stats
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean", f"{rates.mean():.3f} %/yr")
            with col2:
                st.metric("Std Dev", f"{rates.std():.3f} %/yr")
            with col3:
                st.metric("Min", f"{rates.min():.3f} %/yr")
            with col4:
                st.metric("Max", f"{rates.max():.3f} %/yr")
    else:
        st.info("No depth growth rates available")
    
    st.divider()
    
    # Scatter: depth vs growth
    st.subheader("Depth vs Growth Rate")
    if "depth_percent" in matches.columns and "depth_rate_per_year" in matches.columns:
        plot_df = matches[["depth_percent", "depth_rate_per_year"]].dropna()
        if len(plot_df) > 0:
            import plotly.express as px
            fig = px.scatter(plot_df, x="depth_percent", y="depth_rate_per_year",
                             labels={"depth_percent": "Current Depth (%)", 
                                     "depth_rate_per_year": "Growth Rate (%/yr)"},
                             title="Depth vs Growth Rate")
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)


def page_compliance_report():
    """PHMSA compliance report with industry standards."""
    st.header("📋 Compliance Report")
    
    # Add explanatory header
    st.markdown("""
    This page calculates industry-standard integrity metrics per federal regulations:
    - **ASME B31.8S**: Pipeline integrity management standard
    - **API 1163**: In-line inspection qualification standard  
    - **NACE SP0502**: External corrosion assessment standard
    - **PHMSA 49 CFR 192**: Federal pipeline safety regulations
    """)
    
    if not st.session_state.get("run_complete", False) or st.session_state.get("results") is None:
        st.info("⚠️ No alignment results yet. Run an alignment first from the Upload page.")
        return
    
    results = st.session_state.results
    matches = results.get("matches")
    master = results.get("master")  # Contains the actual anomaly data
    source = results.get("source_warped")  # Source run data
    
    if matches is None or matches.empty:
        st.warning("No matched anomalies available for compliance analysis")
        return
    
    # Debug info - show what columns we have
    with st.expander("🔍 Debug: Available Data Columns"):
        st.write(f"Matched pairs columns: {list(matches.columns)}")
        st.write(f"Number of matched pairs: {len(matches)}")
        if master is not None:
            st.write(f"Master run columns: {list(master.columns)[:15]}...")
    
    st.divider()
    
    # === Pipeline Properties Input with Explanations ===
    st.subheader("🔧 Pipeline Properties")
    st.caption("Enter your pipeline's physical specifications. These are used to calculate safe operating pressures.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        diameter = st.number_input(
            "Outer Diameter (inches)", 
            min_value=1.0, value=24.0, step=0.5,
            help="External diameter of the pipe, typically 6-48 inches for transmission lines"
        )
        wall_thickness = st.number_input(
            "Wall Thickness (inches)", 
            min_value=0.1, value=0.375, step=0.025,
            help="Nominal pipe wall thickness, typically 0.25-0.75 inches"
        )
    with col2:
        smys = st.number_input(
            "SMYS (psi)", 
            min_value=10000, value=52000, step=1000,
            help="Specified Minimum Yield Strength - the steel grade. Common values: X52=52,000, X65=65,000"
        )
        maop = st.number_input(
            "MAOP (psi)", 
            min_value=100, value=720, step=10,
            help="Maximum Allowable Operating Pressure - your permitted operating pressure"
        )
    with col3:
        design_factor = st.number_input(
            "Design Factor", 
            min_value=0.1, value=0.72, step=0.01,
            help="ASME design factor: 0.72 (Class 1), 0.60 (Class 2), 0.50 (Class 3), 0.40 (Class 4)"
        )
        is_hca = st.checkbox(
            "High Consequence Area (HCA)", 
            value=False,
            help="Check if pipeline is near populated areas, drinking water, or ecological resources"
        )
    
    st.divider()
    
    # === Calculate Button ===
    if st.button("📊 Calculate Industry Scores", type="primary", use_container_width=True):
        with st.spinner("Calculating ERF, severity, priority..."):
            try:
                from ili_align.industry_scoring import (
                    PipeProperties, calculate_erf, calculate_safe_pressure,
                    classify_severity, get_priority_ranking, calculate_remaining_life,
                    Priority, Severity
                )
                
                pipe = PipeProperties(
                    diameter_in=diameter,
                    wall_thickness_in=wall_thickness,
                    smys_psi=smys,
                    maop_psi=maop,
                    design_factor=design_factor,
                )
                
                # Join matched pairs with master data to get depth/length/width
                # The matches df has run2_row_id which references master
                enriched_rows = []
                
                # Create lookup from master data
                if master is not None and "row_id" in master.columns:
                    master_lookup = master.set_index("row_id").to_dict("index")
                else:
                    master_lookup = {}
                
                if source is not None and "row_id" in source.columns:
                    source_lookup = source.set_index("row_id").to_dict("index")
                else:
                    source_lookup = {}
                
                for _, match_row in matches.iterrows():
                    # Get IDs
                    run2_id = match_row.get("run2_row_id")  # Master (later run)
                    run1_id = match_row.get("run1_row_id")  # Source (earlier run)
                    
                    # Get anomaly data from master
                    master_data = master_lookup.get(run2_id, {})
                    source_data = source_lookup.get(run1_id, {})
                    
                    # Use master (later run) depth for current condition
                    depth_percent = master_data.get("depth_percent")
                    if pd.isna(depth_percent):
                        depth_percent = source_data.get("depth_percent")
                    
                    length_in = master_data.get("length_in", 1.0)
                    if pd.isna(length_in) or length_in <= 0:
                        length_in = 1.0
                    
                    # Get growth rate from matches if available
                    growth_rate = match_row.get("depth_rate_per_year")
                    
                    # Skip if no depth data
                    if pd.isna(depth_percent):
                        continue
                    
                    # Calculate industry scores
                    depth_in = (depth_percent / 100.0) * wall_thickness
                    
                    erf = calculate_erf(depth_in, length_in, pipe)
                    safe_p = calculate_safe_pressure(depth_in, length_in, pipe)
                    severity = classify_severity(depth_percent)
                    
                    remaining_life = None
                    if pd.notna(growth_rate) and growth_rate > 0:
                        remaining_life = calculate_remaining_life(depth_percent, growth_rate)
                    
                    priority = get_priority_ranking(
                        erf if erf != float('inf') else 999.9,
                        severity,
                        growth_rate if pd.notna(growth_rate) else None
                    )
                    
                    enriched_rows.append({
                        "row_id": run2_id,
                        "depth_percent": depth_percent,
                        "length_in": length_in,
                        "erf": erf if erf != float('inf') else 999.9,
                        "safe_pressure_psi": safe_p,
                        "severity": severity.value,
                        "priority": priority.value,
                        "remaining_life_years": remaining_life,
                        "depth_rate_per_year": growth_rate,
                        "abs_distance_ft": master_data.get("abs_distance_ft"),
                    })
                
                if not enriched_rows:
                    st.error("❌ Could not calculate scores - no valid depth data found in matched anomalies")
                    return
                
                enriched = pd.DataFrame(enriched_rows)
                st.session_state.enriched = enriched
                st.session_state.pipe_props = pipe
                st.success(f"✅ Calculated industry scores for {len(enriched)} anomalies!")
                st.rerun()  # Refresh to show results
                
            except Exception as e:
                st.error(f"Error: {e}")
                import traceback
                st.code(traceback.format_exc())
                return
    
    # === Display Results ===
    if "enriched" not in st.session_state:
        st.info("👆 Click 'Calculate Industry Scores' above to generate the compliance report")
        return
    
    enriched = st.session_state.enriched
    
    st.divider()
    
    # === PRIORITY RANKING (ASME B31.8S) ===
    st.subheader("� Repair Priority Ranking")
    st.markdown("""
    **What this means**: Based on ASME B31.8S, each anomaly is assigned a priority:
    - **Immediate**: Repair required before continued operation (ERF ≥ 1.0 or severe with high growth)
    - **Scheduled**: Repair within next maintenance cycle (moderate severity or growing)
    - **Monitored**: Safe to monitor at next inspection (minor severity, stable condition)
    """)
    
    col1, col2, col3 = st.columns(3)
    priority_counts = enriched["priority"].value_counts() if "priority" in enriched.columns else {}
    
    with col1:
        imm_count = priority_counts.get("Immediate", 0)
        st.metric("🚨 Immediate", imm_count)
        if imm_count > 0:
            st.error(f"⚠️ {imm_count} anomalies require immediate attention!")
    with col2:
        st.metric("📅 Scheduled", priority_counts.get("Scheduled", 0))
    with col3:
        st.metric("👁️ Monitored", priority_counts.get("Monitored", 0))
    
    st.divider()
    
    # === SEVERITY CLASSIFICATION (NACE SP0502) ===
    st.subheader("📊 Severity Classification (NACE SP0502)")
    st.markdown("""
    **What this means**: Corrosion severity based on how much wall thickness has been lost:
    - **Minor** (<20% wall loss): Early-stage corrosion, continue monitoring
    - **Moderate** (20-40% wall loss): Significant corrosion, plan repairs
    - **Severe** (>40% wall loss): Critical corrosion, prioritize for repair
    """)
    
    col1, col2, col3 = st.columns(3)
    severity_counts = enriched["severity"].value_counts() if "severity" in enriched.columns else {}
    
    with col1:
        st.metric("✅ Minor (<20%)", severity_counts.get("Minor", 0))
    with col2:
        st.metric("⚠️ Moderate (20-40%)", severity_counts.get("Moderate", 0))
    with col3:
        severe_count = severity_counts.get("Severe", 0)
        st.metric("🔴 Severe (>40%)", severe_count)
        if severe_count > 0:
            st.warning(f"{severe_count} severe anomalies detected")
    
    st.divider()
    
    # === ERF ANALYSIS (ASME B31G Modified) ===
    st.subheader("📈 ERF Analysis (ASME B31G Modified)")
    st.markdown("""
    **What is ERF?** The Estimated Repair Factor compares the pipe's safe pressure to your operating pressure:
    - **ERF < 1.0**: Safe to operate at current MAOP ✅
    - **ERF ≥ 1.0**: Operating pressure exceeds safe pressure - repair required! ⚠️
    
    *Lower ERF = safer pipe condition*
    """)
    
    if "erf" in enriched.columns:
        erf_values = enriched["erf"].dropna()
        erf_values = erf_values[erf_values < 999]  # Exclude error markers
        
        if len(erf_values) > 0:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean ERF", f"{erf_values.mean():.3f}")
            with col2:
                st.metric("Max ERF", f"{erf_values.max():.3f}")
            with col3:
                above_one = int((erf_values >= 1.0).sum())
                st.metric("ERF ≥ 1.0 (Repairs)", above_one)
            with col4:
                pct_safe = (erf_values < 1.0).sum() / len(erf_values) * 100
                st.metric("% Safe", f"{pct_safe:.1f}%")
            
            import plotly.express as px
            fig = px.histogram(
                erf_values, nbins=30, 
                title="ERF Distribution",
                labels={"value": "Estimated Repair Factor (ERF)", "count": "Number of Anomalies"}
            )
            fig.add_vline(x=1.0, line_dash="dash", line_color="red", 
                          annotation_text="Repair Threshold (ERF=1.0)")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # === REMAINING LIFE ANALYSIS ===
    st.subheader("⏱️ Remaining Life Analysis")
    st.markdown("""
    **What this means**: Based on the measured corrosion growth rate, estimated time until 
    the anomaly reaches 80% wall loss (critical threshold requiring repair).
    
    *Only calculated for anomalies showing active growth*
    """)
    
    if "remaining_life_years" in enriched.columns:
        life_values = enriched["remaining_life_years"].dropna()
        if len(life_values) > 0:
            col1, col2, col3 = st.columns(3)
            with col1:
                min_life = life_values.min()
                st.metric("Shortest Remaining Life", f"{min_life:.1f} years")
                if min_life < 5:
                    st.error("⚠️ Some anomalies may become critical within 5 years!")
            with col2:
                st.metric("Average Remaining Life", f"{life_values.mean():.1f} years")
            with col3:
                under_10 = int((life_values < 10).sum())
                st.metric("Critical in <10 years", under_10)
        else:
            st.info("No remaining life data available (requires positive growth rates)")
    
    st.divider()
    
    # === DATA TABLE ===
    st.subheader("📋 Anomaly Details with Industry Scores")
    
    display_cols = ["row_id", "abs_distance_ft", "depth_percent", "erf", "severity", 
                    "priority", "remaining_life_years", "safe_pressure_psi"]
    available = [c for c in display_cols if c in enriched.columns]
    
    # Column descriptions
    col_help = {
        "row_id": "Unique anomaly identifier",
        "abs_distance_ft": "Distance from pipeline start (feet)",
        "depth_percent": "Corrosion depth as % of wall thickness",
        "erf": "Estimated Repair Factor (<1.0 = safe)",
        "severity": "NACE classification (Minor/Moderate/Severe)",
        "priority": "ASME repair priority (Immediate/Scheduled/Monitored)",
        "remaining_life_years": "Estimated years until 80% wall loss",
        "safe_pressure_psi": "Safe operating pressure for this anomaly",
    }
    
    st.dataframe(
        enriched[available].sort_values("erf", ascending=False).head(100), 
        use_container_width=True,
        column_config={col: st.column_config.Column(help=col_help.get(col, "")) for col in available}
    )
    
    st.divider()
    
    # === EXPORT ===
    st.subheader("📥 Export Compliance Report")
    st.markdown("Download your data with industry scores for regulatory compliance or further analysis.")
    
    csv_data = enriched.to_csv(index=False)
    st.download_button(
        "⬇️ Download CSV with Industry Scores",
        csv_data,
        "compliance_anomalies.csv",
        "text/csv",
        use_container_width=True
    )


def page_settings():
    """Settings page."""
    st.header("⚙️ Settings")
    
    st.subheader("Session Info")
    st.write(f"Pipeline run: {'Yes' if st.session_state.run_complete else 'No'}")
    if st.session_state.run_complete:
        results = st.session_state.results
        st.write(f"Technique: {st.session_state.get('technique', 'unknown')}")
        st.write(f"Source year: {results.get('source_year')}")
        st.write(f"Master year: {results.get('master_year')}")
        st.write(f"Delta years: {results.get('delta_years')}")
    
    st.divider()
    
    if st.button("🗑️ Clear Results", type="secondary"):
        st.session_state.results = None
        st.session_state.run_complete = False
        st.success("Results cleared")
        st.rerun()


if __name__ == "__main__":
    main()
