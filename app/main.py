"""
Main Streamlit application for predictive maintenance.

This application provides an interactive interface for:
- Loading sensor data
- Computing features
- Training/evaluating models
- Making predictions
- Viewing component health status
"""

import sys
from pathlib import Path

import streamlit as st

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.components.data_loader import render_data_loader
from app.components.feature_viewer import render_feature_viewer
from app.components.prediction_panel import render_prediction_panel
from app.components.health_dashboard import render_health_dashboard


def main():
    """Main application entry point."""
    st.set_page_config(
        page_title="HydraPrognostics (HyPr) - Predictive Maintenance",
        page_icon="🔧",
        layout="wide"
    )
    
    st.title("🔧 HydraPrognostics (HyPr)")
    st.markdown("**Predictive Maintenance for Critical Hydraulic Systems**")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    data_path = Path(st.sidebar.text_input(
        "Data Path",
        value="data/raw",
        help="Path to raw sensor data directory"
    ))
    
    model_path = Path(st.sidebar.text_input(
        "Model Path",
        value="models/xgboost_model.pkl",
        help="Path to saved model file"
    )) if st.sidebar.checkbox("Use Saved Model") else None
    
    # Main application flow
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data Loading",
        "🔧 Feature Engineering",
        "🔮 Predictions",
        "🏥 Health Dashboard"
    ])
    
    with tab1:
        sensor_data = render_data_loader(data_path)
    
    with tab2:
        if 'sensor_data' in st.session_state:
            features_df = render_feature_viewer(
                st.session_state['sensor_data'],
                data_path
            )
        else:
            st.info("Please load sensor data first (Data Loading tab)")
    
    with tab3:
        if 'features_df' in st.session_state:
            predictions = render_prediction_panel(
                st.session_state['features_df'],
                model_path
            )
        else:
            st.info("Please compute features first (Feature Engineering tab)")
    
    with tab4:
        if 'predictions' in st.session_state:
            targets = None
            if 'features_df' in st.session_state:
                target_cols = ['Cooler_Condition', 'Valve_Condition', 
                             'Pump_Leakage', 'Accumulator_Pressure', 'Stable_Flag']
                features_df = st.session_state['features_df']
                if all(col in features_df.columns for col in target_cols):
                    targets = features_df[target_cols]
            
            render_health_dashboard(
                st.session_state['predictions'],
                targets
            )
        else:
            st.info("Please generate predictions first (Predictions tab)")


if __name__ == "__main__":
    main()
