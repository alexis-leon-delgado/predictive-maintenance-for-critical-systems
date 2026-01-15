"""
Feature engineering pipeline orchestrating data loading and feature computation.

This module provides the FeaturePipeline class that coordinates the complete
feature engineering workflow: loading sensor data, computing features, and
saving the processed feature matrix.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from src.ingestion.loader import HydraulicDataLoader
from src.features.preprocessor import CycleFeaturizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeaturePipeline:
    """
    Orchestrates the complete feature engineering pipeline.
    
    This class coordinates the workflow from raw sensor data to processed
    feature matrix:
    1. Load all sensor data using HydraulicDataLoader
    2. Compute cycle-level features using CycleFeaturizer
    3. Merge with target variables
    4. Optionally save to disk
    
    This pipeline encapsulates the complete feature engineering process,
    making it easy to regenerate features when needed or integrate into
    larger workflows.
    """
    
    def __init__(
        self,
        aggregation_metrics: Optional[list[str]] = None,
        include_targets: bool = True
    ) -> None:
        """
        Initialize the FeaturePipeline.
        
        Args:
            aggregation_metrics: List of statistical metrics to compute.
                If None, uses default metrics (mean, std, min, max, median, peak_to_peak)
            include_targets: Whether to include target variables in output
        """
        self.featurizer = CycleFeaturizer(aggregation_metrics=aggregation_metrics)
        self.include_targets = include_targets
        logger.info("Initialized FeaturePipeline")
    
    def run(
        self,
        data_path: Path,
        output_path: Optional[Path] = None
    ) -> pd.DataFrame:
        """
        Execute the complete feature engineering pipeline.
        
        This method runs the full pipeline:
        1. Load sensor data and targets
        2. Compute aggregated features
        3. Merge features with targets (if include_targets=True)
        4. Save to disk (if output_path provided)
        
        Args:
            data_path: Path to directory containing raw sensor data
            output_path: Optional path to save processed features CSV file
                If None, features are not saved to disk
                
        Returns:
            DataFrame with processed features (and targets if include_targets=True)
        """
        logger.info(f"Starting feature pipeline with data path: {data_path}")
        
        # Step 1: Load sensor data
        loader = HydraulicDataLoader(data_path)
        sensor_data = loader.load_all_sensors()
        
        # Validate sampling rate consistency
        loader.validate_sampling_rate_consistency(sensor_data)
        
        # Step 2: Compute features
        features_df = self.featurizer.compute_cycle_features(sensor_data)
        
        # Step 3: Merge targets if requested
        if self.include_targets:
            targets_df = loader.load_targets()
            features_df = self.featurizer.merge_targets(features_df, targets_df)
        
        # Step 4: Save if output path provided
        if output_path is not None:
            self._save_features(features_df, output_path)
        
        logger.info(
            f"Feature pipeline completed. Generated {len(features_df)} cycles × "
            f"{len(features_df.columns)} features"
        )
        
        return features_df
    
    def _save_features(self, features_df: pd.DataFrame, output_path: Path) -> None:
        """
        Save processed features to CSV file.
        
        Args:
            features_df: DataFrame to save
            output_path: Path to output CSV file
        """
        # Create parent directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            features_df.to_csv(output_path, index=False)
            logger.info(f"Saved features to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save features to {output_path}: {str(e)}")
            raise
