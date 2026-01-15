"""
Abstract base class for predictive maintenance models.

This module defines the common interface that all model classes must implement,
ensuring consistency across different model implementations.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd
import numpy as np


class BaseModel(ABC):
    """
    Abstract base class for all predictive maintenance models.
    
    This class defines the common interface that all model implementations
    must follow. It ensures consistency in model usage across the codebase
    and makes it easy to swap between different model types.
    
    All models must implement:
    - fit(): Train the model on features and targets
    - predict(): Generate predictions for new data
    - evaluate(): Compute performance metrics
    - save(): Persist model to disk
    - load(): Load model from disk
    """
    
    def __init__(self, model_name: str) -> None:
        """
        Initialize the base model.
        
        Args:
            model_name: Name identifier for this model instance
        """
        self.model_name = model_name
        self.is_fitted = False
    
    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame
    ) -> "BaseModel":
        """
        Train the model on features and targets.
        
        Args:
            X: Feature DataFrame with shape (n_samples, n_features)
            y: Target DataFrame with shape (n_samples, n_targets)
                Must have columns matching TARGET_COLUMNS
                
        Returns:
            Self for method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Generate predictions for new data.
        
        Args:
            X: Feature DataFrame with shape (n_samples, n_features)
            
        Returns:
            DataFrame with predictions, shape (n_samples, n_targets)
            Column names should match TARGET_COLUMNS
        """
        pass
    
    @abstractmethod
    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Evaluate model performance on test data.
        
        Args:
            X: Feature DataFrame with shape (n_samples, n_features)
            y: True target DataFrame with shape (n_samples, n_targets)
            
        Returns:
            Dictionary of performance metrics
            Keys: metric names, Values: metric values (may be per-target)
        """
        pass
    
    @abstractmethod
    def save(self, model_path: Path) -> None:
        """
        Save the trained model to disk.
        
        Args:
            model_path: Path where model should be saved
        """
        pass
    
    @classmethod
    @abstractmethod
    def load(cls, model_path: Path) -> "BaseModel":
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to saved model file
            
        Returns:
            Loaded model instance
        """
        pass
    
    def _validate_fitted(self) -> None:
        """Raise error if model is not fitted."""
        if not self.is_fitted:
            raise ValueError(
                f"Model {self.model_name} has not been fitted. "
                "Call fit() before predict() or evaluate()."
            )
