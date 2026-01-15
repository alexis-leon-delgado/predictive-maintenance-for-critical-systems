# HydraPrognostics (HyPr)

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Google-blue.svg)](https://google.github.io/styleguide/pyguide.html)

**HydraPrognostics (HyPr)** - A production-grade predictive maintenance application for hydraulic systems based on the UCI ZeMA dataset.

## 🎯 Project Overview

This project demonstrates a production-grade approach to predictive maintenance, combining domain expertise in physical systems with robust software engineering practices. The system processes multi-frequency sensor data from a hydraulic test rig to predict the health state of four critical components: cooler, valve, pump, and accumulator.

### ✨ Key Features

- **Multi-Frequency Sensor Processing**: Handles sensors operating at 100 Hz, 10 Hz, and 1 Hz sampling rates
- **Physics-Informed Feature Engineering**: Statistical aggregation based on sensor physics (thermal inertia, pressure transients)
- **Multi-Target Prediction**: Simultaneous prediction of 5 component health indicators
- **Production-Ready Architecture**: Object-oriented design with comprehensive error handling
- **Interactive Dashboard**: Streamlit-based web application for data exploration and predictions
- **Comprehensive Testing**: Unit and integration tests for all core components

### Key Challenge: Multi-Frequency Sensor Data

The hydraulic system captures 60-second operating cycles with sensors operating at different sampling rates:

- **High Frequency (100 Hz)**: Pressure sensors (PS1-PS6) and Motor Power (EPS1) - 6000 points per cycle
- **Medium Frequency (10 Hz)**: Flow sensors (FS1-FS2) - 600 points per cycle  
- **Low Frequency (1 Hz)**: Temperature (TS1-TS4), Vibration (VS1), and Virtual sensors (CE, CP, SE) - 60 points per cycle

**Solution**: Statistical feature aggregation per cycle transforms time-series data into a unified feature matrix suitable for machine learning.

## 🏗️ Architecture

The pipeline follows a modular, object-oriented design with clear separation of concerns:

```
┌─────────────────┐
│  Raw Sensor     │
│  Files (TXT)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ HydraulicData  │  ← Data Ingestion & Validation
│ Loader          │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ CycleFeaturizer │  ← Feature Engineering
│ (Statistical    │     (Mean, Std, Peak-to-Peak, etc.)
│  Aggregation)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ XGBoost Multi-  │  ← Multi-Target ML Model
│ Target Model    │     (5 component health indicators)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Streamlit App   │  ← Interactive Dashboard
│ (4 Tabs)        │     (Data, Features, Predictions, Health)
└─────────────────┘
```

### Core Components

1. **Data Ingestion** (`src/ingestion/`): Loads and validates raw sensor data with frequency-aware processing
2. **Feature Engineering** (`src/features/`): Aggregates time-series into cycle-level features using physics-informed statistics
3. **Models** (`src/models/`): Multi-target predictive models (XGBoost) for component health prediction
4. **Visualization** (`src/visualization/`): Interactive Plotly and static Matplotlib plotting utilities
5. **Application** (`app/`): Interactive Streamlit dashboard with 4 main tabs

## 📊 Dataset

- **Source**: [UCI Machine Learning Repository - Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/ml/datasets/Condition+monitoring+of+hydraulic+systems)
- **Instances**: 2,205 operating cycles (60-second cycles each)
- **Sensors**: 17 sensors
  - 6 pressure sensors (PS1-PS6) @ 100 Hz
  - 4 temperature sensors (TS1-TS4) @ 1 Hz
  - 2 flow sensors (FS1-FS2) @ 10 Hz
  - 1 vibration sensor (VS1) @ 1 Hz
  - 1 motor power sensor (EPS1) @ 100 Hz
  - 3 virtual sensors (CE, CP, SE) @ 1 Hz
- **Targets**: 5 condition variables (Cooler, Valve, Pump, Accumulator, Stability)

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip package manager
- Virtual environment (recommended)

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd predictive-maintenance-for-critical-systems
```

2. **Create and activate virtual environment:**
```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download and setup data:**
   - Download the [UCI ZeMA Hydraulic Systems dataset](https://archive.ics.uci.edu/ml/datasets/Condition+monitoring+of+hydraulic+systems)
   - Extract sensor files to `data/raw/`:
     - Sensor files: `PS1.txt` through `PS6.txt`, `TS1.txt` through `TS4.txt`, `FS1.txt`, `FS2.txt`, `VS1.txt`, `EPS1.txt`, `CE.txt`, `CP.txt`, `SE.txt`
     - Target file: `profile.txt`

5. **Run the example:**
```bash
python examples/basic_usage.py
```

6. **Launch the Streamlit app:**
```bash
streamlit run app/main.py
```

## 💻 Usage

### Feature Engineering Pipeline

```python
from pathlib import Path
from src.ingestion.loader import HydraulicDataLoader
from src.features.pipeline import FeaturePipeline

# Load data
loader = HydraulicDataLoader(Path("data/raw"))
sensor_data = loader.load_all_sensors()

# Generate features
pipeline = FeaturePipeline()
features_df = pipeline.run(
    data_path=Path("data/raw"),
    output_path=Path("data/processed/features.csv")
)
```

### Model Training

```python
from pathlib import Path
from src.models.train import train_model

# Train model on processed features
model = train_model(
    features_path=Path("data/processed/features.csv"),
    model_save_path=Path("models/xgboost_model.pkl"),
    test_size=0.2,
    task_type="classification"  # or "regression"
)

# Model automatically evaluates on test set and logs metrics
```

### Making Predictions

```python
from pathlib import Path
from src.models.train import load_trained_model
import pandas as pd

# Load trained model
model = load_trained_model(Path("models/xgboost_model.pkl"))

# Load features for prediction
features_df = pd.read_csv("data/processed/features.csv")
X = features_df.drop(columns=['Cooler_Condition', 'Valve_Condition', 
                               'Pump_Leakage', 'Accumulator_Pressure', 'Stable_Flag'])

# Generate predictions
predictions = model.predict(X)
print(predictions.head())
```

### Streamlit Application

Launch the interactive dashboard:
```bash
streamlit run app/main.py
```

The app provides four main tabs:
- **📊 Data Loading**: Load and inspect raw sensor data
- **🔧 Feature Engineering**: Compute and visualize cycle-level features
- **🔮 Predictions**: Generate component health predictions
- **🏥 Health Dashboard**: Visualize component health status and trends

## 📁 Project Structure

```
predictive-maintenance-for-critical-systems/
├── data/
│   ├── raw/              # Raw sensor data files (PS1.txt, TS1.txt, etc.)
│   └── processed/        # Processed feature matrices (features.csv)
├── src/
│   ├── ingestion/        # Data loading and validation
│   │   └── loader.py     # HydraulicDataLoader class
│   ├── features/         # Feature engineering
│   │   ├── pipeline.py   # FeaturePipeline orchestrator
│   │   └── preprocessor.py  # CycleFeaturizer class
│   ├── models/           # ML models
│   │   ├── base.py       # Abstract base model
│   │   ├── multi_target.py  # Multi-target wrapper
│   │   ├── xgboost_model.py # XGBoost implementation
│   │   └── train.py      # Training utilities
│   ├── visualization/    # Plotting utilities
│   │   └── plots.py      # Plotly/Matplotlib functions
│   └── config.py         # Sensor metadata and configuration
├── app/                  # Streamlit application
│   ├── main.py           # Main app entry point
│   └── components/       # UI components (4 tabs)
├── notebooks/            # Jupyter exploration notebooks
│   ├── 01_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_model_evaluation.ipynb
├── tests/                # Unit and integration tests
│   ├── test_loader.py
│   ├── test_featurizer.py
│   ├── test_models.py
│   └── test_pipeline.py
├── examples/             # Usage examples
│   └── basic_usage.py    # Complete pipeline example
├── models/               # Saved trained models
│   └── xgboost_model.pkl
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🧪 Testing

Run the test suite to verify installation and functionality:

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_models.py -v
```

The test suite covers:
- Data loading and validation
- Feature engineering pipeline
- Model training and prediction
- Model serialization (save/load)
- Multi-target prediction correctness

## 🎨 Design Principles

1. **OOP First**: All logic in classes, no loose scripts
2. **Type Hints**: Complete type annotations throughout (`def func(x: int) -> str:`)
3. **Physics Documentation**: Docstrings explain WHY (physics), not just WHAT
4. **Error Handling**: Robust try/except for all I/O operations
5. **Path Handling**: Use `pathlib.Path`, never string concatenation
6. **Modularity**: Single responsibility per class
7. **Testability**: All components are unit-tested with pytest

## 🔬 Sensor Physics & Feature Engineering

### Pressure Sensors (PS1-PS6)
Measure hydraulic system pressure at different locations. **High-frequency sampling (100 Hz)** captures rapid pressure transients during valve switching and pump operation. 

**Feature Engineering Rationale**: Statistical features like peak-to-peak, standard deviation, and skewness capture pressure oscillations that indicate valve condition. High-frequency sampling is necessary because pressure transients occur on millisecond timescales.

### Temperature Sensors (TS1-TS4)
Measure fluid temperature with **low-frequency sampling (1 Hz)** due to high thermal inertia. 

**Feature Engineering Rationale**: Temperature changes slowly (thermal time constant ~10-30 seconds), so 1 Hz sampling is sufficient. Mean and standard deviation capture thermal behavior over the 60-second cycle, indicating cooler efficiency. Rolling statistics smooth out noise while preserving thermal trends.

### Flow Sensors (FS1-FS2)
Measure volumetric flow rate at **10 Hz**. 

**Feature Engineering Rationale**: Flow patterns reveal pump performance and leakage conditions. Medium-frequency sampling captures flow dynamics without excessive data volume. Features like mean, variance, and autocorrelation detect flow anomalies.

### Motor Power (EPS1)
Electrical power consumption of the hydraulic pump motor at **100 Hz**. 

**Feature Engineering Rationale**: Power consumption patterns indicate pump efficiency and mechanical load. High-frequency sampling captures power transients during pump startup and load changes. Features like peak power, power variance, and energy consumption per cycle are key indicators.

## 🎯 Target Variables

The model predicts 5 component health indicators:

1. **Cooler Condition**: Efficiency percentage
   - `3`: Failure (cooler not functioning)
   - `20`: Reduced efficiency
   - `100`: Full efficiency (optimal)

2. **Valve Condition**: Switching performance
   - `100`: Optimal switching
   - `90`: Small lag in switching
   - `80`: Severe lag in switching
   - `73`: Failure (valve stuck)

3. **Pump Leakage**: Internal leakage severity
   - `0`: No leakage
   - `1`: Weak leakage
   - `2`: Severe leakage

4. **Accumulator Pressure**: Pressure level (bar)
   - `130`: Optimal pressure
   - `115`: Reduced pressure
   - `100`: Severe pressure drop
   - `90`: Failure (pressure too low)

5. **Stable Flag**: System stability indicator
   - `0`: Stable operation
   - `1`: Transient/unstable operation

## 📚 Additional Resources

### Exploration Notebooks

- **`notebooks/01_exploration.ipynb`**: Initial data exploration and sensor analysis
- **`notebooks/02_feature_analysis.ipynb`**: Feature engineering analysis and correlation studies
- **`notebooks/03_model_evaluation.ipynb`**: Model performance evaluation and diagnostics

### Example Scripts

- **`examples/basic_usage.py`**: Complete end-to-end pipeline example demonstrating data loading, feature engineering, model training, and prediction

## 🐛 Troubleshooting

### Common Issues

**Issue**: `FileNotFoundError` when loading sensor data
- **Solution**: Ensure all sensor files are in `data/raw/` directory. Check that filenames match expected format (e.g., `PS1.txt`, `TS1.txt`).

**Issue**: `ModuleNotFoundError` when running scripts
- **Solution**: Ensure virtual environment is activated and dependencies are installed: `pip install -r requirements.txt`

**Issue**: Streamlit app not loading
- **Solution**: Verify Streamlit is installed: `pip install streamlit`. Check that you're in the project root directory.

**Issue**: Model prediction errors
- **Solution**: Ensure feature columns match training data. Use `FeaturePipeline` to generate features with the same configuration as training.

## 📖 Citation

### Dataset Citation

If you use the UCI ZeMA hydraulic systems dataset, please cite:

```
Helwig, N., Pignanelli, E., Schütze, A. (2015). 
Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics. 
In Proc. I2MTC-2015 - 2015 IEEE International Instrumentation and Measurement Technology Conference.
```

### Code Citation

If you use this codebase, please cite:

```
Leon i Delgado, A. (2026). HydraPrognostics (HyPr): Predictive Maintenance for Critical Systems.
GitHub repository: https://github.com/alexis-leon-delgado/predictive-maintenance-for-critical-systems
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Leon i Delgado, Alexis**

Developed as a portfolio project demonstrating MLOps and data engineering capabilities for industrial predictive maintenance systems.

**Key Technologies**: Python, XGBoost, Scikit-learn, Streamlit, Plotly, Pandas, NumPy

**Focus Areas**: Predictive Maintenance, Time-Series Analysis, Multi-Target Learning, Production ML Systems
