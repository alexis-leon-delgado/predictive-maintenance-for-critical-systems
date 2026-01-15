"""
Configuration module for sensor metadata and system parameters.

This module centralizes all sensor metadata including sampling rates,
physical units, and sensor groupings. This configuration is critical
for handling the multi-frequency sensor challenge in the hydraulic dataset.
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class SensorMetadata:
    """Metadata for a single sensor."""
    
    name: str
    physical_quantity: str
    unit: str
    sampling_rate_hz: float
    expected_points_per_cycle: int
    description: str


# Sensor metadata based on UCI ZeMA dataset documentation
SENSOR_METADATA: Dict[str, SensorMetadata] = {
    # High frequency sensors (100 Hz) - 6000 points per 60-second cycle
    "PS1": SensorMetadata(
        name="PS1",
        physical_quantity="Pressure",
        unit="bar",
        sampling_rate_hz=100.0,
        expected_points_per_cycle=6000,
        description="Pressure sensor 1 - measures hydraulic system pressure at primary circuit",
    ),
    "PS2": SensorMetadata(
        name="PS2",
        physical_quantity="Pressure",
        unit="bar",
        sampling_rate_hz=100.0,
        expected_points_per_cycle=6000,
        description="Pressure sensor 2 - measures hydraulic system pressure",
    ),
    "PS3": SensorMetadata(
        name="PS3",
        physical_quantity="Pressure",
        unit="bar",
        sampling_rate_hz=100.0,
        expected_points_per_cycle=6000,
        description="Pressure sensor 3 - measures hydraulic system pressure",
    ),
    "PS4": SensorMetadata(
        name="PS4",
        physical_quantity="Pressure",
        unit="bar",
        sampling_rate_hz=100.0,
        expected_points_per_cycle=6000,
        description="Pressure sensor 4 - measures hydraulic system pressure",
    ),
    "PS5": SensorMetadata(
        name="PS5",
        physical_quantity="Pressure",
        unit="bar",
        sampling_rate_hz=100.0,
        expected_points_per_cycle=6000,
        description="Pressure sensor 5 - measures hydraulic system pressure",
    ),
    "PS6": SensorMetadata(
        name="PS6",
        physical_quantity="Pressure",
        unit="bar",
        sampling_rate_hz=100.0,
        expected_points_per_cycle=6000,
        description="Pressure sensor 6 - measures hydraulic system pressure",
    ),
    "EPS1": SensorMetadata(
        name="EPS1",
        physical_quantity="Motor power",
        unit="W",
        sampling_rate_hz=100.0,
        expected_points_per_cycle=6000,
        description="Motor power sensor - measures electrical power consumption of hydraulic pump motor",
    ),
    # Medium frequency sensors (10 Hz) - 600 points per 60-second cycle
    "FS1": SensorMetadata(
        name="FS1",
        physical_quantity="Volume flow",
        unit="l/min",
        sampling_rate_hz=10.0,
        expected_points_per_cycle=600,
        description="Flow sensor 1 - measures volumetric flow rate in hydraulic circuit",
    ),
    "FS2": SensorMetadata(
        name="FS2",
        physical_quantity="Volume flow",
        unit="l/min",
        sampling_rate_hz=10.0,
        expected_points_per_cycle=600,
        description="Flow sensor 2 - measures volumetric flow rate in hydraulic circuit",
    ),
    # Low frequency sensors (1 Hz) - 60 points per 60-second cycle
    "TS1": SensorMetadata(
        name="TS1",
        physical_quantity="Temperature",
        unit="°C",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="Temperature sensor 1 - measures fluid temperature (high thermal inertia)",
    ),
    "TS2": SensorMetadata(
        name="TS2",
        physical_quantity="Temperature",
        unit="°C",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="Temperature sensor 2 - measures fluid temperature",
    ),
    "TS3": SensorMetadata(
        name="TS3",
        physical_quantity="Temperature",
        unit="°C",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="Temperature sensor 3 - measures fluid temperature",
    ),
    "TS4": SensorMetadata(
        name="TS4",
        physical_quantity="Temperature",
        unit="°C",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="Temperature sensor 4 - measures fluid temperature",
    ),
    "VS1": SensorMetadata(
        name="VS1",
        physical_quantity="Vibration",
        unit="mm/s",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="Vibration sensor - measures mechanical vibration of hydraulic components",
    ),
    "CE": SensorMetadata(
        name="CE",
        physical_quantity="Cooling efficiency (virtual)",
        unit="%",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="Virtual cooling efficiency sensor - computed metric for heat exchanger performance",
    ),
    "CP": SensorMetadata(
        name="CP",
        physical_quantity="Cooling power (virtual)",
        unit="kW",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="Virtual cooling power sensor - computed metric for heat removal capacity",
    ),
    "SE": SensorMetadata(
        name="SE",
        physical_quantity="Efficiency factor",
        unit="%",
        sampling_rate_hz=1.0,
        expected_points_per_cycle=60,
        description="System efficiency factor - overall hydraulic system performance metric",
    ),
}

# Target variable metadata
TARGET_COLUMNS: List[str] = [
    "Cooler_Condition",
    "Valve_Condition",
    "Pump_Leakage",
    "Accumulator_Pressure",
    "Stable_Flag",
]

TARGET_DESCRIPTIONS: Dict[str, str] = {
    "Cooler_Condition": "Cooler condition in % (3: failure, 20: reduced, 100: full efficiency)",
    "Valve_Condition": "Valve condition in % (100: optimal, 90: small lag, 80: severe lag, 73: failure)",
    "Pump_Leakage": "Internal pump leakage (0: none, 1: weak, 2: severe)",
    "Accumulator_Pressure": "Hydraulic accumulator pressure in bar (130: optimal, 115: reduced, 100: severe, 90: failure)",
    "Stable_Flag": "Stability flag (0: stable, 1: conditions may not have reached steady state)",
}

# Sensor groupings by frequency
HIGH_FREQ_SENSORS: List[str] = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1"]
MEDIUM_FREQ_SENSORS: List[str] = ["FS1", "FS2"]
LOW_FREQ_SENSORS: List[str] = ["TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"]

# Expected number of cycles
EXPECTED_NUM_CYCLES: int = 2205

# Cycle duration in seconds
CYCLE_DURATION_SECONDS: float = 60.0

# Default aggregation metrics for feature engineering
DEFAULT_AGGREGATION_METRICS: List[str] = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "peak_to_peak",
]
