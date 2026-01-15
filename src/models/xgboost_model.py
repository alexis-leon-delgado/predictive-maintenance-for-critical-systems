"""
XGBoost-based predictive maintenance model.

This module provides the XGBoostMaintenanceModel class, a specialized
implementation using XGBoost for multi-target prediction of hydraulic
system component health states.
"""

from typing import Dict, Any, Optional
from pathlib import Path

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import cross_val_score, KFold

from src.models.multi_target import MultiTargetModel
from src.config import TARGET_COLUMNS


class XGBoostMaintenanceModel(MultiTargetModel):
    """
    XGBoost-based model for predictive maintenance.
    
    This class extends MultiTargetModel with XGBoost-specific functionality
    including hyperparameter tuning, feature importance analysis, and
    cross-validation capabilities.
    
    XGBoost is chosen for this problem because:
    - Handles mixed feature types well (statistical aggregations)
    - Provides feature importance for interpretability
    - Robust to overfitting with proper regularization
    - Efficient training on tabular data
    
    Attributes:
        feature_importance_: Dictionary of feature importances per target
        best_params_: Best hyperparameters found during tuning
    """
    
    def __init__(
        self,
        task_type: str = "classification",
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        **kwargs
    ) -> None:
        """
        Initialize the XGBoost maintenance model.
        
        Args:
            task_type: 'classification' or 'regression'
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate (shrinkage)
            **kwargs: Additional XGBoost parameters
        """
        # Create XGBoost estimator based on task type
        if task_type == "classification":
            base_estimator = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=42,
                **kwargs
            )
        else:
            base_estimator = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=42,
                **kwargs
            )
        
        super().__init__(
            base_estimator=base_estimator,
            task_type=task_type,
            model_name="XGBoostMaintenanceModel"
        )
        
        self.feature_importance_: Dict[str, Dict[str, float]] = {}
        self.best_params_: Optional[Dict[str, Any]] = None
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame
    ) -> "XGBoostMaintenanceModel":
        """
        Train the XGBoost model and compute feature importances.
        
        Args:
            X: Feature DataFrame with shape (n_samples, n_features)
            y: Target DataFrame with shape (n_samples, n_targets)
                
        Returns:
            Self for method chaining
        """
        # Fit using parent class method
        super().fit(X, y)
        
        # Extract feature importances for each target
        self._compute_feature_importance(X.columns.tolist())
        
        return self
    
    def _compute_feature_importance(self, feature_names: list[str]) -> None:
        """
        Compute feature importance for each target.
        
        Args:
            feature_names: List of feature column names
        """
        self.feature_importance_ = {}
        
        # Get estimators for each target
        estimators = self.multi_output_wrapper.estimators_
        
        for idx, target in enumerate(TARGET_COLUMNS):
            estimator = estimators[idx]
            
            # Get feature importances (XGBoost provides this)
            importances = estimator.feature_importances_
            
            # Create dictionary mapping feature names to importances
            self.feature_importance_[target] = {
                feature: float(importance)
                for feature, importance in zip(feature_names, importances)
            }
    
    def get_top_features(
        self,
        target: str,
        top_k: int = 10
    ) -> Dict[str, float]:
        """
        Get top K most important features for a target.
        
        Args:
            target: Target variable name
            top_k: Number of top features to return
            
        Returns:
            Dictionary of {feature_name: importance} for top K features
        """
        if target not in self.feature_importance_:
            raise ValueError(
                f"Target {target} not found. "
                f"Available targets: {list(self.feature_importance_.keys())}"
            )
        
        importances = self.feature_importance_[target]
        
        # Sort by importance (descending)
        sorted_features = sorted(
            importances.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return dict(sorted_features[:top_k])
    
    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
        cv_folds: int = 5,
        scoring: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Perform cross-validation on the model.
        
        Args:
            X: Feature DataFrame
            y: Target DataFrame
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric (None uses default for task type)
            
        Returns:
            Dictionary of {target: cv_scores} where cv_scores is array of scores
        """
        if scoring is None:
            scoring = "accuracy" if self.task_type == "classification" else "r2"
        
        cv_scores: Dict[str, np.ndarray] = {}
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # For classification, encode target values using the label encoders
        # The underlying estimators were trained with encoded labels, so we must
        # encode the targets before cross-validation
        if self.task_type == "classification" and hasattr(self, 'label_encoders_'):
            y_encoded = y.copy()
            for target_col in TARGET_COLUMNS:
                if target_col in self.label_encoders_:
                    y_encoded[target_col] = self.label_encoders_[target_col].transform(y[target_col])
        else:
            y_encoded = y
        
        for target in TARGET_COLUMNS:
            # Get the estimator for this target
            target_idx = TARGET_COLUMNS.index(target)
            estimator = self.multi_output_wrapper.estimators_[target_idx]
            
            # Use encoded target values for classification, raw for regression
            y_target = y_encoded[target] if self.task_type == "classification" else y[target]
            
            # Perform cross-validation
            scores = cross_val_score(
                estimator,
                X,
                y_target,
                cv=kfold,
                scoring=scoring
            )
            
            cv_scores[target] = scores
        
        return cv_scores
