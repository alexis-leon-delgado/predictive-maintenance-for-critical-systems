"""
Model training script for predictive maintenance.

This module provides functions for training and evaluating the XGBoost
maintenance model on processed feature data.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.xgboost_model import XGBoostMaintenanceModel
from src.config import TARGET_COLUMNS

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_model(
    features_path: Path,
    model_save_path: Optional[Path] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    task_type: str = "classification"
) -> XGBoostMaintenanceModel:
    """
    Train XGBoost model on processed features.
    
    This function orchestrates the complete training workflow:
    1. Load processed features
    2. Split into train/test sets
    3. Train model on training set
    4. Evaluate on test set
    5. Save model (if path provided)
    
    Args:
        features_path: Path to CSV file with processed features and targets
        model_save_path: Optional path to save trained model
        test_size: Proportion of data to use for testing (default: 0.2)
        random_state: Random seed for reproducibility
        task_type: 'classification' or 'regression'
        
    Returns:
        Trained XGBoostMaintenanceModel
    """
    logger.info(f"Loading features from {features_path}")
    
    # Load features
    df = pd.read_csv(features_path)
    
    # Separate features and targets
    feature_cols = [col for col in df.columns if col not in TARGET_COLUMNS]
    X = df[feature_cols]
    y = df[TARGET_COLUMNS]
    
    logger.info(
        f"Loaded {len(df)} samples with {len(feature_cols)} features and "
        f"{len(TARGET_COLUMNS)} targets"
    )
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    logger.info(
        f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples"
    )
    
    # Initialize and train model
    logger.info(f"Training {task_type} model...")
    model = XGBoostMaintenanceModel(task_type=task_type)
    model.fit(X_train, y_train)
    
    # Evaluate on test set
    logger.info("Evaluating model on test set...")
    metrics = model.evaluate(X_test, y_test)
    
    # Log metrics
    for target, target_metrics in metrics.items():
        logger.info(f"\n{target} metrics:")
        for metric_name, metric_value in target_metrics.items():
            logger.info(f"  {metric_name}: {metric_value:.4f}")
    
    # Save model if path provided
    if model_save_path is not None:
        logger.info(f"Saving model to {model_save_path}")
        model.save(model_save_path)
    
    return model


def load_trained_model(model_path: Path) -> XGBoostMaintenanceModel:
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to saved model file
        
    Returns:
        Loaded XGBoostMaintenanceModel
    """
    logger.info(f"Loading model from {model_path}")
    model = XGBoostMaintenanceModel.load(model_path)
    logger.info("Model loaded successfully")
    return model


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m src.models.train <features_csv_path> [model_save_path]")
        sys.exit(1)
    
    features_path = Path(sys.argv[1])
    model_save_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    
    model = train_model(features_path, model_save_path)
    print("Training completed successfully!")
