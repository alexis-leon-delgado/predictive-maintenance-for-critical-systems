"""
Prediction panel component for Streamlit app.

This component provides UI for loading models and making predictions.
"""

from pathlib import Path
from typing import Optional

import streamlit as st
import pandas as pd

from src.models.xgboost_model import XGBoostMaintenanceModel


def render_prediction_panel(
    features_df: pd.DataFrame,
    model_path: Optional[Path] = None
) -> Optional[pd.DataFrame]:
    """
    Render prediction panel component in Streamlit.
    
    Args:
        features_df: DataFrame with features (and optionally targets)
        model_path: Optional path to saved model file
        
    Returns:
        DataFrame with predictions if successful, None otherwise
    """
    st.header("🔮 Model Predictions")
    
    # Model loading section
    if model_path is None:
        model_path_str = st.text_input(
            "Model Path",
            value="models/xgboost_model.pkl",
            help="Path to saved model file"
        )
        model_path = Path(model_path_str) if model_path_str else None
    
    if model_path and st.button("Load Model"):
        try:
            with st.spinner("Loading model..."):
                model = XGBoostMaintenanceModel.load(model_path)
                st.session_state['model'] = model
                st.success("✅ Model loaded successfully")
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
    
    # Prediction section
    if 'model' in st.session_state and features_df is not None:
        model = st.session_state['model']
        
        # Separate features and targets
        target_cols = ['Cooler_Condition', 'Valve_Condition', 'Pump_Leakage', 
                      'Accumulator_Pressure', 'Stable_Flag']
        feature_cols = [col for col in features_df.columns if col not in target_cols]
        X = features_df[feature_cols]
        
        if st.button("Generate Predictions"):
            try:
                with st.spinner("Generating predictions..."):
                    predictions = model.predict(X)
                    
                    st.success(f"✅ Generated predictions for {len(predictions)} cycles")
                    
                    # Display predictions
                    st.subheader("Predictions")
                    st.dataframe(predictions, use_container_width=True)
                    
                    # Store in session state
                    st.session_state['predictions'] = predictions
                    
                    return predictions
                    
            except Exception as e:
                st.error(f"❌ Error generating predictions: {str(e)}")
                return None
    
    # Return existing predictions if available
    if 'predictions' in st.session_state:
        return st.session_state['predictions']
    
    return None
