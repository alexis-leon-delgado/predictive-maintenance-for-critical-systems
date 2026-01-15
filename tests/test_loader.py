"""
Unit tests for HydraulicDataLoader.

Tests data loading, validation, and error handling.
"""

import pytest
from pathlib import Path
import pandas as pd
import numpy as np

from src.ingestion.loader import HydraulicDataLoader
from src.config import EXPECTED_NUM_CYCLES, SENSOR_METADATA


class TestHydraulicDataLoader:
    """Test suite for HydraulicDataLoader."""
    
    @pytest.fixture
    def data_path(self, tmp_path):
        """Create temporary data directory with sample files."""
        data_dir = tmp_path / "data" / "raw"
        data_dir.mkdir(parents=True)
        
        # Create sample sensor files
        for sensor_name, metadata in list(SENSOR_METADATA.items())[:3]:  # Test with first 3 sensors
            file_path = data_dir / f"{sensor_name}.txt"
            # Create sample data: 2205 cycles × expected_points_per_cycle
            sample_data = np.random.randn(
            EXPECTED_NUM_CYCLES, 
            metadata.expected_points_per_cycle
        )
            df = pd.DataFrame(sample_data)
            df.to_csv(file_path, sep='\t', header=False, index=False)
        
        # Create profile file
        profile_path = data_dir / "profile.txt"
        profile_data = np.random.randint(0, 100, size=(EXPECTED_NUM_CYCLES, 5))
        df_profile = pd.DataFrame(profile_data)
        df_profile.to_csv(profile_path, sep='\t', header=False, index=False)
        
        return data_dir
    
    def test_loader_initialization(self, data_path):
        """Test loader initialization."""
        loader = HydraulicDataLoader(data_path)
        assert loader.data_path == data_path
        assert loader.expected_cycles == EXPECTED_NUM_CYCLES
    
    def test_loader_initialization_invalid_path(self):
        """Test loader initialization with invalid path."""
        with pytest.raises(FileNotFoundError):
            HydraulicDataLoader(Path("nonexistent/path"))
    
    def test_load_sensor(self, data_path):
        """Test loading a single sensor."""
        loader = HydraulicDataLoader(data_path)
        
        # Test loading first available sensor
        sensor_name = list(SENSOR_METADATA.keys())[0]
        df = loader.load_sensor(sensor_name)
        
        assert isinstance(df, pd.DataFrame)
        metadata = SENSOR_METADATA[sensor_name]
        assert df.shape == (EXPECTED_NUM_CYCLES, metadata.expected_points_per_cycle)
    
    def test_load_sensor_invalid_name(self, data_path):
        """Test loading sensor with invalid name."""
        loader = HydraulicDataLoader(data_path)
        
        with pytest.raises(ValueError):
            loader.load_sensor("INVALID_SENSOR")
    
    def test_load_all_sensors(self, data_path):
        """Test loading all available sensors."""
        loader = HydraulicDataLoader(data_path)
        sensor_data = loader.load_all_sensors()
        
        assert isinstance(sensor_data, dict)
        assert len(sensor_data) > 0
        
        # Verify all loaded sensors have correct shape
        for sensor_name, df in sensor_data.items():
            assert isinstance(df, pd.DataFrame)
            metadata = SENSOR_METADATA[sensor_name]
            assert df.shape[0] == EXPECTED_NUM_CYCLES
            assert df.shape[1] == metadata.expected_points_per_cycle
    
    def test_load_targets(self, data_path):
        """Test loading target variables."""
        loader = HydraulicDataLoader(data_path)
        targets_df = loader.load_targets()
        
        assert isinstance(targets_df, pd.DataFrame)
        assert targets_df.shape == (EXPECTED_NUM_CYCLES, 5)
        assert list(targets_df.columns) == [
            'Cooler_Condition', 'Valve_Condition', 'Pump_Leakage',
            'Accumulator_Pressure', 'Stable_Flag'
        ]
    
    def test_validate_data(self, data_path):
        """Test data validation."""
        loader = HydraulicDataLoader(data_path)
        
        # Valid data
        df = pd.DataFrame(np.random.randn(EXPECTED_NUM_CYCLES, 6000))
        assert loader.validate_data(df, (EXPECTED_NUM_CYCLES, 6000)) is True
        
        # Invalid shape
        df_invalid = pd.DataFrame(np.random.randn(100, 6000))
        assert loader.validate_data(df_invalid, (EXPECTED_NUM_CYCLES, 6000)) is False
