"""
Unit tests for the normalize module.

Tests clock parsing and schema normalization.
"""

import pytest
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str(pytest.importorskip("pathlib").Path(__file__).parent.parent / "src"))

from ili_align.normalize import (
    parse_clock_to_degrees,
    normalize_run,
    _normalize_internal_external,
    _compute_upstream_weld_abs,
)


class TestParseClockToDegrees:
    """Tests for clock string to degrees conversion."""
    
    def test_twelve_oclock_is_zero(self):
        """12:00 should map to 0 degrees."""
        assert parse_clock_to_degrees("12:00") == 0.0
        assert parse_clock_to_degrees("12:00:00") == 0.0
    
    def test_three_oclock_is_90(self):
        """3:00 should map to 90 degrees."""
        assert parse_clock_to_degrees("03:00") == 90.0
        assert parse_clock_to_degrees("3:00") == 90.0
        assert parse_clock_to_degrees("03:00:00") == 90.0
    
    def test_six_oclock_is_180(self):
        """6:00 should map to 180 degrees."""
        assert parse_clock_to_degrees("06:00") == 180.0
        assert parse_clock_to_degrees("6:00") == 180.0
    
    def test_nine_oclock_is_270(self):
        """9:00 should map to 270 degrees."""
        assert parse_clock_to_degrees("09:00") == 270.0
        assert parse_clock_to_degrees("9:00") == 270.0
    
    def test_half_hour_positions(self):
        """Half-hour positions should add 15 degrees."""
        # 1:30 = 1.5 hours * 30 = 45 degrees
        assert parse_clock_to_degrees("01:30") == 45.0
        # 4:30 = 4.5 hours * 30 = 135 degrees
        assert parse_clock_to_degrees("04:30") == 135.0
    
    def test_with_seconds(self):
        """Handle hh:mm:ss format."""
        # 3:00:00 = 90 degrees
        assert parse_clock_to_degrees("03:00:00") == 90.0
        # 3:00:30 should be very close to 90
        result = parse_clock_to_degrees("03:00:30")
        assert 90 < result < 91
    
    def test_none_input(self):
        """None input should return None."""
        assert parse_clock_to_degrees(None) is None
    
    def test_nan_input(self):
        """NaN input should return None."""
        assert parse_clock_to_degrees(np.nan) is None
    
    def test_empty_string(self):
        """Empty string should return None."""
        assert parse_clock_to_degrees("") is None
        assert parse_clock_to_degrees("   ") is None
    
    def test_invalid_format(self):
        """Invalid formats should return None."""
        assert parse_clock_to_degrees("invalid") is None
        assert parse_clock_to_degrees("25:00") is None  # Invalid hour
        assert parse_clock_to_degrees("12:61") is None  # Invalid minute


class TestNormalizeInternalExternal:
    """Tests for internal/external normalization."""
    
    def test_internal_variants(self):
        """Various internal representations should normalize to 'Internal'."""
        assert _normalize_internal_external("Internal") == "Internal"
        assert _normalize_internal_external("internal") == "Internal"
        assert _normalize_internal_external("ID") == "Internal"
        assert _normalize_internal_external("YES") == "Internal"
        assert _normalize_internal_external("yes") == "Internal"
    
    def test_external_variants(self):
        """Various external representations should normalize to 'External'."""
        assert _normalize_internal_external("External") == "External"
        assert _normalize_internal_external("external") == "External"
        assert _normalize_internal_external("OD") == "External"
        assert _normalize_internal_external("NO") == "External"
        assert _normalize_internal_external("no") == "External"
    
    def test_none_and_nan(self):
        """None and NaN should return None."""
        assert _normalize_internal_external(None) is None
        assert _normalize_internal_external(np.nan) is None


class TestComputeUpstreamWeldAbs:
    """Tests for upstream weld absolute distance computation."""
    
    def test_positive_relative_distance(self):
        """Test with positive relative distance."""
        abs_dist = pd.Series([1000.0, 2000.0])
        rel_to_upstream = pd.Series([10.0, 20.0])
        
        result = _compute_upstream_weld_abs(abs_dist, rel_to_upstream)
        
        assert result[0] == 990.0
        assert result[1] == 1980.0
    
    def test_negative_relative_distance(self):
        """Test with negative relative distance (per formula: use abs value)."""
        abs_dist = pd.Series([1000.0, 2000.0])
        rel_to_upstream = pd.Series([-10.0, -20.0])
        
        result = _compute_upstream_weld_abs(abs_dist, rel_to_upstream)
        
        # Result should be abs_dist - |rel_to_upstream|
        assert result[0] == 990.0
        assert result[1] == 1980.0
    
    def test_with_nan_values(self):
        """NaN values should propagate."""
        abs_dist = pd.Series([1000.0, np.nan, 2000.0])
        rel_to_upstream = pd.Series([10.0, 20.0, np.nan])
        
        result = _compute_upstream_weld_abs(abs_dist, rel_to_upstream)
        
        assert result[0] == 990.0
        assert pd.isna(result[1])
        assert pd.isna(result[2])


class TestNormalizeRun:
    """Tests for full run normalization."""
    
    def test_2022_schema_mapping(self):
        """Test that 2022 columns map correctly."""
        df = pd.DataFrame({
            "Joint Number": [100, 101],
            "Joint Length [ft]": [40.0, 40.0],
            "WT [in]": [0.344, 0.344],
            "ILI Wheel Count \n[ft.]": [1000.0, 2000.0],
            "Event Description": ["Girth Weld", "Metal Loss"],
            "O'clock\n[hh:mm]": ["12:00", "03:00"],
        })
        
        result = normalize_run(df, "2022")
        
        assert "joint_number" in result.columns
        assert "abs_distance_ft" in result.columns
        assert "event_type" in result.columns
        assert result["joint_number"].iloc[0] == 100
        assert result["abs_distance_ft"].iloc[0] == 1000.0
    
    def test_row_id_generated(self):
        """Row IDs should be unique and include year."""
        df = pd.DataFrame({
            "Joint Number": [100, 101, 102],
            "ILI Wheel Count \n[ft.]": [1000.0, 2000.0, 3000.0],
        })
        
        result = normalize_run(df, "2022")
        
        assert len(result["row_id"].unique()) == 3
        assert all("2022" in str(rid) for rid in result["row_id"])
    
    def test_invalid_year_raises(self):
        """Invalid year should raise ValueError."""
        df = pd.DataFrame({"col": [1, 2, 3]})
        
        with pytest.raises(ValueError, match="Unsupported year"):
            normalize_run(df, "2000")
