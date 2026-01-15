"""
Integration tests for complete pipeline.

Tests the full workflow from data loading to model prediction.
"""

import pytest
from pathlib import Path
import pandas as pd
import numpy as np

from src.ingestion.loader import HydraulicDataLoader
from src.features.pipeline import FeaturePipeline
from src.models.xgboost_model import XGBoostMaintenanceModel
from src.config import EXPECTED_NUM_CYCLES, SENSOR_METADATA, TARGET_COLUMNS


class TestPipeline:
    """Integration test suite for complete pipeline."""
    
    @pytest.fixture
    def sample_data_directory(self, tmp_path):
        """Create complete sample dataset."""
        data_dir = tmp_path / "data" / "raw"
        data_dir.mkdir(parents=True)
        
        # Create sample sensor files
        for sensor_name, metadata in list(SENSOR_METADATA.items())[:5]:  # Use first 5 sensors
            file_path = data_dir / f"{sensor_name}.txt"
            sample_data = np.random.randn(
                EXPECTED_NUM_CYCLES,
                metadata.expected_points_per_cycle
            )
            df = pd.DataFrame(sample_data)
            df.to_csv(file_path, sep='\t', header=False, index=False)
        
        # Create profile file
        profile_path = data_dir / "profile.txt"
        profile_data = np.column_stack([
            np.random.choice([3, 20, 100], EXPECTED_NUM_CYCLES),  # Cooler
            np.random.choice([73, 80, 90, 100], EXPECTED_NUM_CYCLES),  # Valve
            np.random.choice([0, 1, 2], EXPECTED_NUM_CYCLES),  # Pump
            np.random.choice([90, 100, 115, 130], EXPECTED_NUM_CYCLES),  # Accumulator
            np.random.choice([0, 1], EXPECTED_NUM_CYCLES),  # Stable
        ])
        df_profile = pd.DataFrame(profile_data)
        df_profile.to_csv(profile_path, sep='\t', header=False, index=False)
        
        return data_dir
    
    def test_complete_pipeline(self, sample_data_directory, tmp_path):
        """Test complete pipeline: load → features → train → predict."""
        # Step 1: Load data
        loader = HydraulicDataLoader(sample_data_directory)
        sensor_data = loader.load_all_sensors()
        targets_df = loader.load_targets()
        
        assert len(sensor_data) > 0
        assert len(targets_df) == EXPECTED_NUM_CYCLES
        
        # Step 2: Compute features
        pipeline = FeaturePipeline(include_targets=True)
        features_df = pipeline.run(sample_data_directory)
        
        assert len(features_df) == EXPECTED_NUM_CYCLES
        assert all(col in features_df.columns for col in TARGET_COLUMNS)
        
        # Step 3: Train model
        feature_cols = [col for col in features_df.columns if col not in TARGET_COLUMNS]
        X = features_df[feature_cols]
        y = features_df[TARGET_COLUMNS]
        
        # Use smaller subset for faster testing
        X_train = X[:100]
        y_train = y[:100]
        
        model = XGBoostMaintenanceModel(
            task_type="classification",
            n_estimators=10  # Small for testing
        )
        model.fit(X_train, y_train)
        
        assert model.is_fitted
        
        # Step 4: Predict
        X_test = X[100:110]
        predictions = model.predict(X_test)
        
        assert len(predictions) == 10
        assert list(predictions.columns) == TARGET_COLUMNS
        
        # Step 5: Evaluate
        y_test = y[100:110]
        metrics = model.evaluate(X_test, y_test)
        
        assert len(metrics) == len(TARGET_COLUMNS)
        for target in TARGET_COLUMNS:
            assert target in metrics
