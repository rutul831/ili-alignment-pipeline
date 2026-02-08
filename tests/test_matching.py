"""
Unit tests for the matching module.

Tests gate logic, scoring, and greedy assignment.
"""

import pytest
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str(pytest.importorskip("pathlib").Path(__file__).parent.parent / "src"))

from ili_align.matching import (
    is_anomaly,
    filter_anomalies,
    passes_gates,
    score_candidate,
    _circular_difference,
    generate_candidates,
    match_anomalies,
)
from ili_align.config import PipelineConfig


@pytest.fixture
def default_config():
    """Create a default configuration for testing."""
    return PipelineConfig(
        run1_year="2015",
        run2_year="2022",
        delta_years=7,
        dist_tol_ft=10.0,
        clock_tol_deg=30.0,
        joint_tol=1,
    )


class TestIsAnomaly:
    """Tests for anomaly detection."""
    
    def test_depth_present_is_anomaly(self):
        """Row with depth_percent should be an anomaly."""
        row = pd.Series({"depth_percent": 15.0, "length_in": np.nan})
        assert is_anomaly(row) is True
    
    def test_length_present_is_anomaly(self):
        """Row with length_in should be an anomaly."""
        row = pd.Series({"depth_percent": np.nan, "length_in": 2.5})
        assert is_anomaly(row) is True
    
    def test_width_present_is_anomaly(self):
        """Row with width_in should be an anomaly."""
        row = pd.Series({"depth_percent": np.nan, "width_in": 1.5})
        assert is_anomaly(row) is True
    
    def test_internal_external_present_is_anomaly(self):
        """Row with internal_external should be an anomaly."""
        row = pd.Series({"depth_percent": np.nan, "internal_external": "External"})
        assert is_anomaly(row) is True
    
    def test_all_nan_not_anomaly(self):
        """Row with all NaN values should not be an anomaly."""
        row = pd.Series({
            "depth_percent": np.nan,
            "length_in": np.nan,
            "width_in": np.nan,
            "internal_external": np.nan,
        })
        assert is_anomaly(row) is False


class TestCircularDifference:
    """Tests for circular angle difference calculation."""
    
    def test_same_angle(self):
        """Same angle should have 0 difference."""
        assert _circular_difference(90.0, 90.0) == 0.0
    
    def test_opposite_angles(self):
        """Opposite angles (180 apart) should have 180 difference."""
        assert _circular_difference(0.0, 180.0) == 180.0
        assert _circular_difference(90.0, 270.0) == 180.0
    
    def test_wraparound(self):
        """Should handle wraparound correctly."""
        # 350 and 10 are 20 degrees apart, not 340
        assert _circular_difference(350.0, 10.0) == 20.0
        assert _circular_difference(10.0, 350.0) == 20.0
    
    def test_nan_returns_nan(self):
        """NaN input should return NaN."""
        assert np.isnan(_circular_difference(np.nan, 90.0))
        assert np.isnan(_circular_difference(90.0, np.nan))


class TestPassesGates:
    """Tests for gate logic."""
    
    def test_distance_gate_pass(self, default_config):
        """Should pass when distance is within tolerance."""
        r2 = pd.Series({"corrected_distance_ft": 100.0, "abs_distance_ft": 100.0})
        r1 = pd.Series({"abs_distance_ft": 105.0})
        
        passes, details = passes_gates(r2, r1, default_config)
        
        assert passes is True
        assert details["distance_delta_ft"] == 5.0
    
    def test_distance_gate_fail(self, default_config):
        """Should fail when distance exceeds tolerance."""
        r2 = pd.Series({"corrected_distance_ft": 100.0, "abs_distance_ft": 100.0})
        r1 = pd.Series({"abs_distance_ft": 120.0})  # 20 ft away, tolerance is 10
        
        passes, details = passes_gates(r2, r1, default_config)
        
        assert passes is False
        assert details["reason"] == "distance_too_far"
    
    def test_clock_gate_pass(self, default_config):
        """Should pass when clock difference is within tolerance."""
        r2 = pd.Series({
            "corrected_distance_ft": 100.0,
            "abs_distance_ft": 100.0,
            "clock_degrees": 90.0,
        })
        r1 = pd.Series({
            "abs_distance_ft": 100.0,
            "clock_degrees": 100.0,  # 10 degrees apart, tolerance is 30
        })
        
        passes, _ = passes_gates(r2, r1, default_config)
        assert passes is True
    
    def test_clock_gate_fail(self, default_config):
        """Should fail when clock difference exceeds tolerance."""
        r2 = pd.Series({
            "corrected_distance_ft": 100.0,
            "abs_distance_ft": 100.0,
            "clock_degrees": 90.0,
        })
        r1 = pd.Series({
            "abs_distance_ft": 100.0,
            "clock_degrees": 180.0,  # 90 degrees apart, tolerance is 30
        })
        
        passes, details = passes_gates(r2, r1, default_config)
        
        assert passes is False
        assert details["reason"] == "clock_mismatch"
    
    def test_internal_external_must_match(self, default_config):
        """Should fail when internal/external disagrees."""
        r2 = pd.Series({
            "corrected_distance_ft": 100.0,
            "abs_distance_ft": 100.0,
            "internal_external": "Internal",
        })
        r1 = pd.Series({
            "abs_distance_ft": 100.0,
            "internal_external": "External",
        })
        
        passes, details = passes_gates(r2, r1, default_config)
        
        assert passes is False
        assert details["reason"] == "internal_external_mismatch"
    
    def test_joint_gate_pass(self, default_config):
        """Should pass when joint numbers are within tolerance."""
        r2 = pd.Series({
            "corrected_distance_ft": 100.0,
            "abs_distance_ft": 100.0,
            "joint_number": 100,
        })
        r1 = pd.Series({
            "abs_distance_ft": 100.0,
            "joint_number": 101,  # 1 apart, tolerance is 1
        })
        
        passes, _ = passes_gates(r2, r1, default_config)
        assert passes is True
    
    def test_joint_gate_fail(self, default_config):
        """Should fail when joint numbers exceed tolerance."""
        r2 = pd.Series({
            "corrected_distance_ft": 100.0,
            "abs_distance_ft": 100.0,
            "joint_number": 100,
        })
        r1 = pd.Series({
            "abs_distance_ft": 100.0,
            "joint_number": 105,  # 5 apart, tolerance is 1
        })
        
        passes, details = passes_gates(r2, r1, default_config)
        
        assert passes is False
        assert details["reason"] == "joint_mismatch"


class TestScoreCandidate:
    """Tests for candidate scoring."""
    
    def test_perfect_match_high_score(self, default_config):
        """Perfect match should have high score."""
        r2 = pd.Series({
            "corrected_distance_ft": 100.0,
            "abs_distance_ft": 100.0,
            "clock_degrees": 90.0,
            "depth_percent": 20.0,
            "length_in": 2.0,
            "width_in": 1.5,
        })
        r1 = pd.Series({
            "abs_distance_ft": 100.0,
            "clock_degrees": 90.0,
            "depth_percent": 20.0,
            "length_in": 2.0,
            "width_in": 1.5,
        })
        
        score, _ = score_candidate(r2, r1, default_config)
        
        assert score == 1.0
    
    def test_score_decreases_with_distance(self, default_config):
        """Score should decrease as distance difference increases."""
        base_r2 = pd.Series({"corrected_distance_ft": 100.0, "abs_distance_ft": 100.0})
        
        r1_close = pd.Series({"abs_distance_ft": 102.0})
        r1_far = pd.Series({"abs_distance_ft": 108.0})
        
        score_close, _ = score_candidate(base_r2, r1_close, default_config)
        score_far, _ = score_candidate(base_r2, r1_far, default_config)
        
        assert score_close > score_far


class TestMatchAnomalies:
    """Tests for full anomaly matching."""
    
    def test_greedy_one_to_one(self, default_config):
        """Should produce one-to-one matching."""
        run1 = pd.DataFrame({
            "row_id": ["r1_1", "r1_2"],
            "abs_distance_ft": [100.0, 200.0],
            "depth_percent": [15.0, 20.0],
        })
        run2 = pd.DataFrame({
            "row_id": ["r2_1", "r2_2"],
            "abs_distance_ft": [100.0, 200.0],
            "corrected_distance_ft": [100.0, 200.0],
            "depth_percent": [16.0, 22.0],
        })
        
        result = match_anomalies(run1, run2, default_config)
        
        # Should have 2 matches
        assert len(result) == 2
        
        # Each run1 and run2 row should appear only once
        assert len(result["run1_row_id"].unique()) == 2
        assert len(result["run2_row_id"].unique()) == 2
    
    def test_empty_inputs_return_empty(self, default_config):
        """Empty inputs should return empty result."""
        run1 = pd.DataFrame(columns=["row_id", "abs_distance_ft", "depth_percent"])
        run2 = pd.DataFrame(columns=["row_id", "corrected_distance_ft", "depth_percent"])
        
        result = match_anomalies(run1, run2, default_config)
        
        assert result.empty
