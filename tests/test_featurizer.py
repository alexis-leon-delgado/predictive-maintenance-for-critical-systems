"""
Unit tests for CycleFeaturizer.

Tests feature computation, aggregation, and target merging.
"""

import pytest
import pandas as pd
import numpy as np

from src.features.preprocessor import CycleFeaturizer
from src.config import TARGET_COLUMNS, EXPECTED_NUM_CYCLES


class TestCycleFeaturizer:
    """Test suite for CycleFeaturizer."""
    
    @pytest.fixture
    def sample_sensor_data(self):
        """Create sample sensor data for testing."""
        return {
            "PS1": pd.DataFrame(np.random.randn(EXPECTED_NUM_CYCLES, 6000)),
            "TS1": pd.DataFrame(np.random.randn(EXPECTED_NUM_CYCLES, 60)),
        }
    
    @pytest.fixture
    def sample_targets(self):
        """Create sample target data."""
        return pd.DataFrame({
            "Cooler_Condition": np.random.choice([3, 20, 100], EXPECTED_NUM_CYCLES),
            "Valve_Condition": np.random.choice([73, 80, 90, 100], EXPECTED_NUM_CYCLES),
            "Pump_Leakage": np.random.choice([0, 1, 2], EXPECTED_NUM_CYCLES),
            "Accumulator_Pressure": np.random.choice([90, 100, 115, 130], EXPECTED_NUM_CYCLES),
            "Stable_Flag": np.random.choice([0, 1], EXPECTED_NUM_CYCLES),
        })
    
    def test_featurizer_initialization(self):
        """Test featurizer initialization."""
        featurizer = CycleFeaturizer()
        assert len(featurizer.aggregation_metrics) > 0
    
    def test_featurizer_custom_metrics(self):
        """Test featurizer with custom metrics."""
        custom_metrics = ["mean", "std", "min"]
        featurizer = CycleFeaturizer(aggregation_metrics=custom_metrics)
        assert featurizer.aggregation_metrics == custom_metrics
    
    def test_featurizer_invalid_metrics(self):
        """Test featurizer with invalid metrics."""
        with pytest.raises(ValueError):
            CycleFeaturizer(aggregation_metrics=["invalid_metric"])
    
    def test_compute_cycle_features(self, sample_sensor_data):
        """Test feature computation."""
        featurizer = CycleFeaturizer()
        features_df = featurizer.compute_cycle_features(sample_sensor_data)
        
        assert isinstance(features_df, pd.DataFrame)
        assert len(features_df) == EXPECTED_NUM_CYCLES
        
        # Check that features were created for each sensor
        expected_features = len(sample_sensor_data) * len(featurizer.aggregation_metrics)
        assert len(features_df.columns) == expected_features
        
        # Check feature names
        for sensor_name in sample_sensor_data.keys():
            for metric in featurizer.aggregation_metrics:
                feature_name = f"{sensor_name}_{metric}"
                assert feature_name in features_df.columns
    
    def test_compute_cycle_features_empty_data(self):
        """Test feature computation with empty data."""
        featurizer = CycleFeaturizer()
        
        with pytest.raises(ValueError):
            featurizer.compute_cycle_features({})
    
    def test_merge_targets(self, sample_sensor_data, sample_targets):
        """Test merging targets with features."""
        featurizer = CycleFeaturizer()
        features_df = featurizer.compute_cycle_features(sample_sensor_data)
        combined_df = featurizer.merge_targets(features_df, sample_targets)
        
        assert isinstance(combined_df, pd.DataFrame)
        assert len(combined_df) == EXPECTED_NUM_CYCLES
        
        # Check that all target columns are present
        for target_col in TARGET_COLUMNS:
            assert target_col in combined_df.columns
        
        # Check that feature columns are still present
        assert len(combined_df.columns) == len(features_df.columns) + len(TARGET_COLUMNS)
    
    def test_merge_targets_mismatched_cycles(self, sample_sensor_data):
        """Test merging targets with mismatched cycle count."""
        featurizer = CycleFeaturizer()
        features_df = featurizer.compute_cycle_features(sample_sensor_data)
        
        # Create targets with wrong number of cycles
        wrong_targets = pd.DataFrame({
            col: np.random.randint(0, 100, 100)
            for col in TARGET_COLUMNS
        })
        
        with pytest.raises(ValueError):
            featurizer.merge_targets(features_df, wrong_targets)
    
    def test_aggregate_sensor_metrics(self, sample_sensor_data):
        """Test that all metrics are computed correctly."""
        featurizer = CycleFeaturizer()
        
        sensor_name = "PS1"
        df = sample_sensor_data[sensor_name]
        aggregated = featurizer._aggregate_sensor(df, sensor_name)
        
        # Check that all metrics are present
        for metric in featurizer.aggregation_metrics:
            assert f"{sensor_name}_{metric}" in aggregated.columns
        
        # Check that values are reasonable
        assert aggregated[f"{sensor_name}_mean"].notna().all()
        assert aggregated[f"{sensor_name}_std"].notna().all()
        assert (aggregated[f"{sensor_name}_max"] >= aggregated[f"{sensor_name}_min"]).all()
