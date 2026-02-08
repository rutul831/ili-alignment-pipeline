"""
Unit tests for the correction module.

Tests piecewise linear interpolation and extrapolation.
"""

import pytest
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str(pytest.importorskip("pathlib").Path(__file__).parent.parent / "src"))

from ili_align.correction import (
    build_piecewise_linear_mapper,
    build_piecewise_linear_mapper_vectorized,
    apply_correction,
)


class TestBuildPiecewiseLinearMapper:
    """Tests for piecewise linear mapper construction."""
    
    def test_empty_anchors_returns_identity(self):
        """Empty anchors should return identity function."""
        anchors = pd.DataFrame(columns=["run1_anchor_abs_ft", "run2_anchor_abs_ft"])
        mapper = build_piecewise_linear_mapper(anchors)
        
        assert mapper(100.0) == 100.0
        assert mapper(500.0) == 500.0
    
    def test_single_anchor_applies_offset(self):
        """Single anchor should apply constant offset."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [1000.0],
            "run2_anchor_abs_ft": [1010.0],
        })
        mapper = build_piecewise_linear_mapper(anchors)
        
        # Offset is 1000 - 1010 = -10
        assert mapper(1010.0) == 1000.0
        assert mapper(2010.0) == 2000.0
        assert mapper(10.0) == 0.0
    
    def test_two_anchors_linear_interpolation(self):
        """Two anchors should give linear mapping between them."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [0.0, 100.0],
            "run2_anchor_abs_ft": [0.0, 110.0],
        })
        mapper = build_piecewise_linear_mapper(anchors)
        
        # At run2=55, should map to run1=50 (midpoint)
        assert abs(mapper(55.0) - 50.0) < 0.01
        
        # At endpoints
        assert mapper(0.0) == 0.0
        assert mapper(110.0) == 100.0
    
    def test_extrapolation_below_first_anchor(self):
        """Should extrapolate using first segment slope below first anchor."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [100.0, 200.0],
            "run2_anchor_abs_ft": [100.0, 200.0],  # 1:1 mapping
        })
        mapper = build_piecewise_linear_mapper(anchors)
        
        # Below first anchor, should follow the same 1:1 slope
        assert mapper(50.0) == 50.0
    
    def test_extrapolation_above_last_anchor(self):
        """Should extrapolate using last segment slope above last anchor."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [100.0, 200.0],
            "run2_anchor_abs_ft": [100.0, 200.0],  # 1:1 mapping
        })
        mapper = build_piecewise_linear_mapper(anchors)
        
        # Above last anchor, should follow the same 1:1 slope
        assert mapper(250.0) == 250.0
    
    def test_nan_returns_nan(self):
        """NaN input should return NaN."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [0.0, 100.0],
            "run2_anchor_abs_ft": [0.0, 100.0],
        })
        mapper = build_piecewise_linear_mapper(anchors)
        
        assert np.isnan(mapper(np.nan))
    
    def test_multiple_anchors_interpolation(self):
        """Multiple anchors should give proper piecewise interpolation."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [0.0, 100.0, 300.0],
            "run2_anchor_abs_ft": [0.0, 100.0, 350.0],
        })
        mapper = build_piecewise_linear_mapper(anchors)
        
        # First segment: 1:1 mapping
        assert mapper(50.0) == 50.0
        
        # Second segment: run2 100->350 maps to run1 100->300
        # At run2=225 (midpoint of 100-350), should map to run1=200 (midpoint of 100-300)
        assert abs(mapper(225.0) - 200.0) < 0.01


class TestBuildPiecewiseLinearMapperVectorized:
    """Tests for vectorized piecewise linear mapper."""
    
    def test_array_mapping(self):
        """Should correctly map arrays of values."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [0.0, 100.0],
            "run2_anchor_abs_ft": [0.0, 100.0],
        })
        mapper = build_piecewise_linear_mapper_vectorized(anchors)
        
        input_arr = np.array([0.0, 50.0, 100.0])
        result = mapper(input_arr)
        
        np.testing.assert_array_almost_equal(result, [0.0, 50.0, 100.0])
    
    def test_extrapolation_both_ends(self):
        """Should extrapolate correctly at both ends."""
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [100.0, 200.0],
            "run2_anchor_abs_ft": [100.0, 200.0],
        })
        mapper = build_piecewise_linear_mapper_vectorized(anchors)
        
        input_arr = np.array([50.0, 150.0, 250.0])
        result = mapper(input_arr)
        
        np.testing.assert_array_almost_equal(result, [50.0, 150.0, 250.0])


class TestApplyCorrection:
    """Tests for applying correction to run2 DataFrame."""
    
    def test_adds_corrected_distance_column(self):
        """Should add corrected_distance_ft column."""
        run2 = pd.DataFrame({
            "abs_distance_ft": [1000.0, 2000.0, 3000.0],
            "row_id": ["r1", "r2", "r3"],
        })
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [0.0, 5000.0],
            "run2_anchor_abs_ft": [0.0, 5000.0],
        })
        
        result = apply_correction(run2, anchors)
        
        assert "corrected_distance_ft" in result.columns
        # 1:1 mapping, so corrected should equal original
        np.testing.assert_array_almost_equal(
            result["corrected_distance_ft"].values,
            [1000.0, 2000.0, 3000.0]
        )
    
    def test_does_not_modify_original(self):
        """Should not modify the original DataFrame."""
        run2 = pd.DataFrame({
            "abs_distance_ft": [1000.0, 2000.0],
            "row_id": ["r1", "r2"],
        })
        anchors = pd.DataFrame({
            "run1_anchor_abs_ft": [0.0, 5000.0],
            "run2_anchor_abs_ft": [0.0, 5000.0],
        })
        
        result = apply_correction(run2, anchors)
        
        assert "corrected_distance_ft" not in run2.columns
        assert "corrected_distance_ft" in result.columns
