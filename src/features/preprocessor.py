"""
Feature engineering for cycle-level statistical aggregation.

This module provides the CycleFeaturizer class for transforming raw time-series
sensor data into aggregated statistical features per operating cycle. This approach
solves the multi-frequency sensor challenge by computing consistent features
regardless of sampling rate.
"""

import logging
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

from src.config import (
    DEFAULT_AGGREGATION_METRICS,
    TARGET_COLUMNS,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CycleFeaturizer:
    """
    Transforms time-series sensor data into cycle-level statistical features.
    
    This class implements the core feature engineering strategy: statistical
    aggregation per cycle. Instead of using raw time-series data (which would
    require resampling or handling variable-length sequences), we compute
    statistical metrics for each 60-second operating cycle.
    
    The physics rationale:
    - Pressure sensors (100 Hz): Statistical features capture pressure oscillations,
      peak values, and variability that indicate valve switching behavior and
      system health.
    - Temperature sensors (1 Hz): Mean and standard deviation capture thermal
      behavior over the cycle, indicating cooler efficiency and heat transfer.
    - Flow sensors (10 Hz): Aggregated metrics reveal flow patterns indicating
      pump performance and leakage conditions.
    
    This approach produces a unified feature matrix where each row is one cycle
    and columns are aggregated features (e.g., PS1_mean, PS1_std, TS1_mean, etc.).
    
    Attributes:
        aggregation_metrics: List of statistical metrics to compute per sensor
    """
    
    def __init__(
        self, 
        aggregation_metrics: Optional[List[str]] = None
    ) -> None:
        """
        Initialize the CycleFeaturizer.
        
        Args:
            aggregation_metrics: List of metrics to compute. Options:
                - 'mean': Average value over the cycle
                - 'std': Standard deviation (variability)
                - 'min': Minimum value
                - 'max': Maximum value
                - 'median': Median value (robust to outliers)
                - 'peak_to_peak': Range (max - min)
                Defaults to all metrics if None.
        """
        if aggregation_metrics is None:
            aggregation_metrics = DEFAULT_AGGREGATION_METRICS.copy()
        
        self.aggregation_metrics = aggregation_metrics
        self._validate_metrics()
        
        logger.info(
            f"Initialized CycleFeaturizer with metrics: {self.aggregation_metrics}"
        )
    
    def _validate_metrics(self) -> None:
        """Validate that all requested metrics are supported."""
        valid_metrics = {
            "mean", "std", "min", "max", "median", "peak_to_peak"
        }
        
        invalid = set(self.aggregation_metrics) - valid_metrics
        if invalid:
            raise ValueError(
                f"Invalid aggregation metrics: {invalid}. "
                f"Valid options: {valid_metrics}"
            )
    
    def compute_cycle_features(
        self, 
        sensor_data: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Compute aggregated features for all sensors.
        
        This method processes all sensors in the input dictionary and computes
        statistical features for each cycle. The result is a unified DataFrame
        where each row represents one operating cycle and columns are features
        like 'PS1_mean', 'PS1_std', 'TS1_mean', etc.
        
        Args:
            sensor_data: Dictionary mapping sensor names to DataFrames
                Each DataFrame should have shape (num_cycles, num_time_points)
                
        Returns:
            DataFrame with shape (num_cycles, num_features)
            Column names follow pattern: {sensor_name}_{metric}
        """
        if not sensor_data:
            raise ValueError("sensor_data dictionary is empty")
        
        feature_dfs: List[pd.DataFrame] = []
        
        for sensor_name, df in sensor_data.items():
            logger.info(f"Computing features for {sensor_name}...")
            sensor_features = self._aggregate_sensor(df, sensor_name)
            feature_dfs.append(sensor_features)
        
        # Concatenate all sensor features horizontally
        features_df = pd.concat(feature_dfs, axis=1)
        
        # Ensure cycles are aligned (should already be, but verify)
        num_cycles = len(features_df)
        logger.info(
            f"Generated feature matrix: {num_cycles} cycles × {len(features_df.columns)} features"
        )
        
        return features_df
    
    def _aggregate_sensor(
        self, 
        df: pd.DataFrame, 
        sensor_name: str
    ) -> pd.DataFrame:
        """
        Compute statistical aggregations for a single sensor.
        
        This method computes the requested statistical metrics for each cycle
        (row) in the sensor DataFrame. The metrics are computed across all
        time points (columns) within each cycle.
        
        Args:
            df: Sensor DataFrame with shape (num_cycles, num_time_points)
            sensor_name: Name of the sensor (for column naming)
            
        Returns:
            DataFrame with shape (num_cycles, num_metrics)
            Column names: {sensor_name}_{metric}
        """
        features_dict: Dict[str, pd.Series] = {}
        
        for metric in self.aggregation_metrics:
            if metric == "mean":
                features_dict[f"{sensor_name}_mean"] = df.mean(axis=1)
            
            elif metric == "std":
                features_dict[f"{sensor_name}_std"] = df.std(axis=1)
                # Fill NaN for std when all values are the same (std=0)
                features_dict[f"{sensor_name}_std"] = features_dict[
                    f"{sensor_name}_std"
                ].fillna(0.0)
            
            elif metric == "min":
                features_dict[f"{sensor_name}_min"] = df.min(axis=1)
            
            elif metric == "max":
                features_dict[f"{sensor_name}_max"] = df.max(axis=1)
            
            elif metric == "median":
                features_dict[f"{sensor_name}_median"] = df.median(axis=1)
            
            elif metric == "peak_to_peak":
                # Peak-to-peak: range (max - min)
                features_dict[f"{sensor_name}_peak_to_peak"] = (
                    df.max(axis=1) - df.min(axis=1)
                )
        
        # Combine into DataFrame
        features_df = pd.DataFrame(features_dict)
        
        return features_df
    
    def merge_targets(
        self, 
        features_df: pd.DataFrame, 
        targets_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Merge target variables with feature matrix.
        
        This method combines the computed features with the target variables
        from profile.txt. The targets are appended as additional columns to
        the feature DataFrame.
        
        Args:
            features_df: Feature DataFrame with shape (num_cycles, num_features)
            targets_df: Target DataFrame with shape (num_cycles, 5)
                Must have columns: Cooler_Condition, Valve_Condition,
                Pump_Leakage, Accumulator_Pressure, Stable_Flag
                
        Returns:
            Combined DataFrame with features and targets
            Shape: (num_cycles, num_features + 5)
        """
        # Validate target columns
        missing_cols = set(TARGET_COLUMNS) - set(targets_df.columns)
        if missing_cols:
            raise ValueError(
                f"Missing target columns: {missing_cols}. "
                f"Expected: {TARGET_COLUMNS}"
            )
        
        # Ensure same number of cycles
        if len(features_df) != len(targets_df):
            raise ValueError(
                f"Cycle count mismatch: features has {len(features_df)} cycles, "
                f"targets has {len(targets_df)} cycles"
            )
        
        # Merge on index (cycle number)
        combined_df = pd.concat(
            [features_df, targets_df[TARGET_COLUMNS]], 
            axis=1
        )
        
        logger.info(
            f"Merged targets: final shape {combined_df.shape} "
            f"({len(features_df.columns)} features + {len(TARGET_COLUMNS)} targets)"
        )
        
        return combined_df
