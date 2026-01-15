"""
Unit tests for model classes.

Tests model training, prediction, evaluation, and persistence.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from src.models.xgboost_model import XGBoostMaintenanceModel
from src.config import TARGET_COLUMNS, EXPECTED_NUM_CYCLES


class TestXGBoostMaintenanceModel:
    """Test suite for XGBoostMaintenanceModel."""
    
    @pytest.fixture
    def sample_features(self):
        """Create sample feature data."""
        n_features = 50
        return pd.DataFrame(
            np.random.randn(EXPECTED_NUM_CYCLES, n_features),
            columns=[f"feature_{i}" for i in range(n_features)]
        )
    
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
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = XGBoostMaintenanceModel(task_type="classification")
        assert model.task_type == "classification"
        assert not model.is_fitted
    
    def test_model_fit(self, sample_features, sample_targets):
        """Test model training."""
        model = XGBoostMaintenanceModel(task_type="classification")
        model.fit(sample_features, sample_targets)
        
        assert model.is_fitted
        assert len(model.feature_importance_) == len(TARGET_COLUMNS)
    
    def test_model_predict_before_fit(self, sample_features):
        """Test that prediction fails before fitting."""
        model = XGBoostMaintenanceModel(task_type="classification")
        
        with pytest.raises(ValueError):
            model.predict(sample_features)
    
    def test_model_predict(self, sample_features, sample_targets):
        """Test model prediction."""
        model = XGBoostMaintenanceModel(task_type="classification")
        model.fit(sample_features, sample_targets)
        
        predictions = model.predict(sample_features[:10])
        
        assert isinstance(predictions, pd.DataFrame)
        assert len(predictions) == 10
        assert list(predictions.columns) == TARGET_COLUMNS
    
    def test_model_evaluate(self, sample_features, sample_targets):
        """Test model evaluation."""
        model = XGBoostMaintenanceModel(task_type="classification")
        model.fit(sample_features, sample_targets)
        
        metrics = model.evaluate(sample_features[:100], sample_targets[:100])
        
        assert isinstance(metrics, dict)
        assert len(metrics) == len(TARGET_COLUMNS)
        
        for target in TARGET_COLUMNS:
            assert target in metrics
            assert "accuracy" in metrics[target] or "r2_score" in metrics[target]
    
    def test_model_save_load(self, sample_features, sample_targets):
        """Test model saving and loading."""
        model = XGBoostMaintenanceModel(task_type="classification")
        model.fit(sample_features, sample_targets)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "test_model.pkl"
            model.save(model_path)
            
            assert model_path.exists()
            
            # Load model
            loaded_model = XGBoostMaintenanceModel.load(model_path)
            
            assert loaded_model.is_fitted
            assert loaded_model.task_type == model.task_type
            
            # Test that loaded model can predict
            predictions = loaded_model.predict(sample_features[:10])
            assert len(predictions) == 10
    
    def test_get_top_features(self, sample_features, sample_targets):
        """Test getting top features."""
        model = XGBoostMaintenanceModel(task_type="classification")
        model.fit(sample_features, sample_targets)
        
        top_features = model.get_top_features("Cooler_Condition", top_k=5)
        
        assert isinstance(top_features, dict)
        assert len(top_features) == 5
