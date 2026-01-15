"""
Multi-target model wrapper for handling multiple prediction targets.

This module provides the MultiTargetModel class that wraps scikit-learn's
multi-output functionality to handle the 5 target variables in the hydraulic
maintenance problem.
"""

from typing import Dict, Any, List
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.base import ClassifierMixin, RegressorMixin

from src.models.base import BaseModel
from src.config import TARGET_COLUMNS


class MultiTargetModel(BaseModel):
    """
    Wrapper for multi-target prediction using scikit-learn's multi-output.
    
    This class handles the 5 target variables in the hydraulic maintenance
    problem: Cooler_Condition, Valve_Condition, Pump_Leakage,
    Accumulator_Pressure, and Stable_Flag.
    
    The model can handle both classification and regression tasks:
    - Classification: Uses MultiOutputClassifier
    - Regression: Uses MultiOutputRegressor
    
    Attributes:
        base_estimator: The underlying estimator (one per target)
        task_type: 'classification' or 'regression'
        multi_output_wrapper: MultiOutputClassifier or MultiOutputRegressor
        label_encoders_: Dictionary of LabelEncoder instances for each target
            (only used for classification tasks)
    """
    
    def __init__(
        self,
        base_estimator: Any,
        task_type: str = "classification",
        model_name: str = "MultiTargetModel"
    ) -> None:
        """
        Initialize the MultiTargetModel.
        
        Args:
            base_estimator: Scikit-learn estimator to use for each target
                Must implement fit() and predict() methods
            task_type: Type of task - 'classification' or 'regression'
            model_name: Name identifier for this model
        """
        super().__init__(model_name)
        
        if task_type not in ["classification", "regression"]:
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got {task_type}"
            )
        
        self.base_estimator = base_estimator
        self.task_type = task_type
        
        # Create appropriate multi-output wrapper
        if task_type == "classification":
            self.multi_output_wrapper = MultiOutputClassifier(base_estimator)
            # Initialize label encoders for classification tasks
            # These map semantic values (e.g., 3, 20, 100) to consecutive integers (0, 1, 2)
            self.label_encoders_: Dict[str, LabelEncoder] = {}
        else:
            self.multi_output_wrapper = MultiOutputRegressor(base_estimator)
            self.label_encoders_ = {}  # Not used for regression
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame
    ) -> "MultiTargetModel":
        """
        Train the multi-target model.
        
        Args:
            X: Feature DataFrame with shape (n_samples, n_features)
            y: Target DataFrame with shape (n_samples, n_targets)
                Must have columns matching TARGET_COLUMNS
                
        Returns:
            Self for method chaining
        """
        # Validate target columns
        missing_cols = set(TARGET_COLUMNS) - set(y.columns)
        if missing_cols:
            raise ValueError(
                f"Missing target columns: {missing_cols}. "
                f"Expected: {TARGET_COLUMNS}"
            )
        
        # Ensure targets are in correct order
        y_ordered = y[TARGET_COLUMNS].copy()
        
        # For classification tasks, encode labels to consecutive integers [0, 1, 2, ...]
        # XGBoost requires class labels to start from 0 and be consecutive
        if self.task_type == "classification":
            y_encoded = y_ordered.copy()
            for target_col in TARGET_COLUMNS:
                # Create and fit label encoder for this target
                le = LabelEncoder()
                y_encoded[target_col] = le.fit_transform(y_ordered[target_col])
                self.label_encoders_[target_col] = le
        else:
            y_encoded = y_ordered
        
        # Fit the multi-output model
        self.multi_output_wrapper.fit(X, y_encoded)
        self.is_fitted = True
        
        return self
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Generate predictions for all targets.
        
        Args:
            X: Feature DataFrame with shape (n_samples, n_features)
            
        Returns:
            DataFrame with predictions, shape (n_samples, n_targets)
            Column names match TARGET_COLUMNS
            For classification, predictions are decoded back to original semantic values
        """
        self._validate_fitted()
        
        predictions_encoded = self.multi_output_wrapper.predict(X)
        
        # Convert to DataFrame with proper column names
        predictions_df = pd.DataFrame(
            predictions_encoded,
            columns=TARGET_COLUMNS,
            index=X.index
        )
        
        # For classification tasks, decode labels back to original semantic values
        if self.task_type == "classification":
            for target_col in TARGET_COLUMNS:
                if target_col in self.label_encoders_:
                    le = self.label_encoders_[target_col]
                    predictions_df[target_col] = le.inverse_transform(
                        predictions_df[target_col].astype(int)
        )
        
        return predictions_df
    
    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Evaluate model performance on all targets.
        
        Computes appropriate metrics based on task type:
        - Classification: Accuracy, F1-score, etc.
        - Regression: R², MAE, RMSE, etc.
        
        Args:
            X: Feature DataFrame with shape (n_samples, n_features)
            y: True target DataFrame with shape (n_samples, n_targets)
            
        Returns:
            Dictionary of performance metrics
            Structure: {target_name: {metric_name: value}}
        """
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            r2_score,
            mean_absolute_error,
            mean_squared_error,
        )
        
        self._validate_fitted()
        
        predictions = self.predict(X)
        metrics: Dict[str, Any] = {}
        
        for target in TARGET_COLUMNS:
            y_true = y[target]
            y_pred = predictions[target]
            
            target_metrics: Dict[str, float] = {}
            
            if self.task_type == "classification":
                target_metrics["accuracy"] = accuracy_score(y_true, y_pred)
                target_metrics["f1_score"] = f1_score(
                    y_true, y_pred, average="weighted", zero_division=0
                )
            else:  # regression
                target_metrics["r2_score"] = r2_score(y_true, y_pred)
                target_metrics["mae"] = mean_absolute_error(y_true, y_pred)
                target_metrics["rmse"] = np.sqrt(
                    mean_squared_error(y_true, y_pred)
                )
            
            metrics[target] = target_metrics
        
        return metrics
    
    def save(self, model_path: Path) -> None:
        """
        Save the trained model to disk using joblib.
        
        Args:
            model_path: Path where model should be saved
        """
        import joblib
        
        self._validate_fitted()
        
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_path)
    
    @classmethod
    def load(cls, model_path: Path) -> "MultiTargetModel":
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to saved model file
            
        Returns:
            Loaded model instance
        """
        import joblib
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = joblib.load(model_path)
        
        if not isinstance(model, cls):
            raise ValueError(
                f"Loaded model is not a {cls.__name__} instance"
            )
        
        return model
