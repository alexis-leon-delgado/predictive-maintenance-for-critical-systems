"""
Basic usage example for the predictive maintenance pipeline.

This script demonstrates how to use the main components of the pipeline:
1. Loading sensor data
2. Computing features
3. Training a model
4. Making predictions
"""

from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.loader import HydraulicDataLoader
from src.features.pipeline import FeaturePipeline
from src.models.train import train_model


def main():
    """Main example function."""
    print("=" * 60)
    print("HydraPrognostics (HyPr) - Basic Usage Example")
    print("=" * 60)
    
    # Configuration
    data_path = Path("data/raw")
    features_output_path = Path("data/processed/features.csv")
    model_output_path = Path("models/xgboost_model.pkl")
    
    # Step 1: Load sensor data
    print("\n[Step 1] Loading sensor data...")
    try:
        loader = HydraulicDataLoader(data_path)
        sensor_data = loader.load_all_sensors()
        print(f"✅ Loaded {len(sensor_data)} sensors:")
        for sensor_name, df in sensor_data.items():
            print(f"   - {sensor_name}: {df.shape[0]} cycles × {df.shape[1]} points/cycle")
        
        # Load targets
        targets_df = loader.load_targets()
        print(f"✅ Loaded targets: {targets_df.shape}")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please ensure data files are in data/raw/ directory")
        return
    
    # Step 2: Compute features
    print("\n[Step 2] Computing cycle-level features...")
    try:
        pipeline = FeaturePipeline(include_targets=True)
        features_df = pipeline.run(
            data_path=data_path,
            output_path=features_output_path
        )
        print(f"✅ Generated features: {features_df.shape}")
        print(f"   - Features: {len([c for c in features_df.columns if c not in ['Cooler_Condition', 'Valve_Condition', 'Pump_Leakage', 'Accumulator_Pressure', 'Stable_Flag']])}")
        print(f"   - Targets: 5")
        
    except Exception as e:
        print(f"❌ Error computing features: {e}")
        return
    
    # Step 3: Train model
    print("\n[Step 3] Training XGBoost model...")
    try:
        model = train_model(
            features_path=features_output_path,
            model_save_path=model_output_path,
            test_size=0.2
        )
        print("✅ Model trained and saved successfully")
        
        # Display feature importance for one target
        print("\n[Step 4] Top 10 features for Cooler_Condition:")
        top_features = model.get_top_features("Cooler_Condition", top_k=10)
        for feature, importance in top_features.items():
            print(f"   - {feature}: {importance:.4f}")
        
    except Exception as e:
        print(f"❌ Error training model: {e}")
        return
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"1. Run Streamlit app: streamlit run app/main.py")
    print(f"2. Explore features in notebooks/")
    print(f"3. Check model performance metrics")


if __name__ == "__main__":
    main()
