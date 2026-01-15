"""
Data loader for hydraulic sensor data from UCI ZeMA dataset.

This module provides the HydraulicDataLoader class for loading and validating
raw sensor data files. The loader handles the multi-frequency sensor challenge
by validating expected shapes based on sampling rates.
"""

import logging
from pathlib import Path
from typing import Dict, Tuple, Optional

import pandas as pd
import numpy as np

from src.config import (
    SENSOR_METADATA,
    EXPECTED_NUM_CYCLES,
    TARGET_COLUMNS,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HydraulicDataLoader:
    """
    Loads and validates hydraulic sensor data from raw text files.
    
    This class handles the loading of multi-frequency sensor data from the
    UCI ZeMA hydraulic systems dataset. It validates data integrity, checks
    for missing values, and ensures consistent cycle counts across all sensors.
    
    The loader is designed to handle the physics-based challenge of different
    sampling rates: pressure sensors at 100 Hz (6000 points/cycle), flow sensors
    at 10 Hz (600 points/cycle), and temperature sensors at 1 Hz (60 points/cycle).
    
    Attributes:
        data_path: Path to directory containing raw sensor data files
        expected_cycles: Expected number of operating cycles (default: 2205)
    """
    
    def __init__(self, data_path: Path, expected_cycles: int = EXPECTED_NUM_CYCLES) -> None:
        """
        Initialize the HydraulicDataLoader.
        
        Args:
            data_path: Path to directory containing raw sensor data files (.txt format)
            expected_cycles: Expected number of operating cycles in the dataset
            
        Raises:
            FileNotFoundError: If data_path does not exist
        """
        if not data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {data_path}")
        
        self.data_path = data_path
        self.expected_cycles = expected_cycles
        logger.info(f"Initialized HydraulicDataLoader with data path: {data_path}")
    
    def load_sensor(self, sensor_name: str) -> pd.DataFrame:
        """
        Load a single sensor file.
        
        Loads a tab-separated sensor data file and validates its shape against
        expected dimensions based on the sensor's sampling rate.
        
        Args:
            sensor_name: Name of the sensor (e.g., 'PS1', 'TS1', 'FS1')
            
        Returns:
            DataFrame with shape (num_cycles, num_points_per_cycle)
            Rows represent cycles, columns represent time points within a cycle
            
        Raises:
            FileNotFoundError: If sensor file does not exist
            ValueError: If data shape does not match expected dimensions
        """
        if sensor_name not in SENSOR_METADATA:
            raise ValueError(
                f"Unknown sensor: {sensor_name}. "
                f"Available sensors: {list(SENSOR_METADATA.keys())}"
            )
        
        sensor_meta = SENSOR_METADATA[sensor_name]
        file_path = self.data_path / f"{sensor_name}.txt"
        
        if not file_path.exists():
            raise FileNotFoundError(
                f"Sensor file not found: {file_path}. "
                f"Expected file for {sensor_meta.physical_quantity} sensor."
            )
        
        try:
            # Load tab-separated data (no header, all numeric)
            df = pd.read_csv(file_path, sep='\t', header=None)
            
            # Validate shape
            expected_shape = (self.expected_cycles, sensor_meta.expected_points_per_cycle)
            if not self.validate_data(df, expected_shape):
                raise ValueError(
                    f"Data shape mismatch for {sensor_name}. "
                    f"Expected {expected_shape}, got {df.shape}"
                )
            
            # Check for missing values
            if df.isnull().any().any():
                missing_count = df.isnull().sum().sum()
                logger.warning(
                    f"{sensor_name} contains {missing_count} missing values. "
                    "Dataset documentation states no missing values expected."
                )
            
            logger.info(
                f"Loaded {sensor_name} ({sensor_meta.physical_quantity}): "
                f"shape {df.shape}, sampling rate {sensor_meta.sampling_rate_hz} Hz"
            )
            
            return df
            
        except pd.errors.EmptyDataError:
            raise ValueError(f"Sensor file {file_path} is empty")
        except Exception as e:
            raise RuntimeError(f"Error loading sensor {sensor_name}: {str(e)}")
    
    def load_all_sensors(self) -> Dict[str, pd.DataFrame]:
        """
        Load all available sensor files from the data directory.
        
        Automatically discovers and loads all sensor files that match known
        sensor names from the configuration. This method handles the complete
        sensor suite including pressure, temperature, flow, vibration, and
        virtual sensors.
        
        Returns:
            Dictionary mapping sensor names to DataFrames
            Keys are sensor names (e.g., 'PS1', 'TS1'), values are DataFrames
            
        Raises:
            FileNotFoundError: If no sensor files are found
        """
        sensor_data: Dict[str, pd.DataFrame] = {}
        loaded_count = 0
        missing_sensors: list[str] = []
        
        for sensor_name in SENSOR_METADATA.keys():
            file_path = self.data_path / f"{sensor_name}.txt"
            
            if file_path.exists():
                try:
                    sensor_data[sensor_name] = self.load_sensor(sensor_name)
                    loaded_count += 1
                except Exception as e:
                    logger.error(f"Failed to load {sensor_name}: {str(e)}")
                    missing_sensors.append(sensor_name)
            else:
                logger.warning(f"Sensor file not found: {file_path}")
                missing_sensors.append(sensor_name)
        
        if loaded_count == 0:
            raise FileNotFoundError(
                f"No sensor files found in {self.data_path}. "
                "Please ensure sensor data files are present."
            )
        
        logger.info(
            f"Successfully loaded {loaded_count} sensors. "
            f"Missing sensors: {missing_sensors if missing_sensors else 'None'}"
        )
        
        return sensor_data
    
    def load_targets(self) -> pd.DataFrame:
        """
        Load target variables from profile.txt.
        
        The profile file contains cycle-wise annotations of component health
        states: cooler condition, valve condition, pump leakage, accumulator
        pressure, and stability flag.
        
        Returns:
            DataFrame with shape (num_cycles, 5)
            Columns: Cooler_Condition, Valve_Condition, Pump_Leakage,
                     Accumulator_Pressure, Stable_Flag
            
        Raises:
            FileNotFoundError: If profile.txt does not exist
            ValueError: If profile shape is incorrect
        """
        profile_path = self.data_path / "profile.txt"
        
        if not profile_path.exists():
            raise FileNotFoundError(
                f"Profile file not found: {profile_path}. "
                "This file contains target variables for model training."
            )
        
        try:
            df = pd.read_csv(profile_path, sep='\t', header=None)
            
            # Validate shape: should be (num_cycles, 5 targets)
            expected_shape = (self.expected_cycles, len(TARGET_COLUMNS))
            if df.shape != expected_shape:
                raise ValueError(
                    f"Profile shape mismatch. Expected {expected_shape}, got {df.shape}"
                )
            
            # Set column names
            df.columns = TARGET_COLUMNS
            
            # Check for missing values
            if df.isnull().any().any():
                missing_count = df.isnull().sum().sum()
                logger.warning(
                    f"Profile contains {missing_count} missing values. "
                    "Dataset documentation states no missing values expected."
                )
            
            logger.info(f"Loaded target variables: shape {df.shape}")
            
            return df
            
        except pd.errors.EmptyDataError:
            raise ValueError(f"Profile file {profile_path} is empty")
        except Exception as e:
            raise RuntimeError(f"Error loading profile: {str(e)}")
    
    def validate_data(
        self, 
        df: pd.DataFrame, 
        expected_shape: Tuple[int, int]
    ) -> bool:
        """
        Validate DataFrame shape matches expected dimensions.
        
        This method ensures data integrity by checking that the loaded data
        has the correct number of cycles and time points per cycle based on
        the sensor's sampling rate.
        
        Args:
            df: DataFrame to validate
            expected_shape: Tuple of (expected_rows, expected_columns)
            
        Returns:
            True if shape matches expected dimensions, False otherwise
        """
        actual_shape = df.shape
        
        if actual_shape != expected_shape:
            logger.warning(
                f"Shape validation failed: expected {expected_shape}, "
                f"got {actual_shape}"
            )
            return False
        
        return True
    
    def validate_sampling_rate_consistency(self, sensor_data: Dict[str, pd.DataFrame]) -> bool:
        """
        Validate that sensors within the same frequency group have consistent shapes.
        
        This method checks that all sensors in a frequency group (high, medium, low)
        have the same number of time points per cycle, which should match their
        sampling rate (100 Hz → 6000 points, 10 Hz → 600 points, 1 Hz → 60 points).
        
        Args:
            sensor_data: Dictionary of sensor DataFrames
            
        Returns:
            True if all sensors in each frequency group have consistent shapes
        """
        from src.config import HIGH_FREQ_SENSORS, MEDIUM_FREQ_SENSORS, LOW_FREQ_SENSORS
        
        # Group sensors by frequency
        high_freq_shapes = {
            name: sensor_data[name].shape[1] 
            for name in HIGH_FREQ_SENSORS 
            if name in sensor_data
        }
        medium_freq_shapes = {
            name: sensor_data[name].shape[1] 
            for name in MEDIUM_FREQ_SENSORS 
            if name in sensor_data
        }
        low_freq_shapes = {
            name: sensor_data[name].shape[1] 
            for name in LOW_FREQ_SENSORS 
            if name in sensor_data
        }
        
        # Check consistency within each group
        all_consistent = True
        
        if high_freq_shapes:
            unique_shapes = set(high_freq_shapes.values())
            if len(unique_shapes) > 1:
                logger.warning(
                    f"High frequency sensors have inconsistent shapes: {high_freq_shapes}"
                )
                all_consistent = False
        
        if medium_freq_shapes:
            unique_shapes = set(medium_freq_shapes.values())
            if len(unique_shapes) > 1:
                logger.warning(
                    f"Medium frequency sensors have inconsistent shapes: {medium_freq_shapes}"
                )
                all_consistent = False
        
        if low_freq_shapes:
            unique_shapes = set(low_freq_shapes.values())
            if len(unique_shapes) > 1:
                logger.warning(
                    f"Low frequency sensors have inconsistent shapes: {low_freq_shapes}"
                )
                all_consistent = False
        
        return all_consistent
