"""
Feature viewer component for Streamlit app.

This component displays computed features and their statistics.
"""

from pathlib import Path
from typing import Optional

import streamlit as st
import pandas as pd

from src.features.pipeline import FeaturePipeline


def render_feature_viewer(
    sensor_data: dict,
    data_path: Path
) -> Optional[pd.DataFrame]:
    """
    Render feature viewer component in Streamlit.
    
    Args:
        sensor_data: Dictionary of sensor DataFrames
        data_path: Path to raw data directory
        
    Returns:
        DataFrame with computed features if successful, None otherwise
    """
    st.header("🔧 Feature Engineering")
    
    if st.button("Compute Features"):
        try:
            with st.spinner("Computing cycle-level features..."):
                pipeline = FeaturePipeline(include_targets=True)
                features_df = pipeline.run(data_path)
                
                st.success(
                    f"✅ Generated {len(features_df)} cycles × "
                    f"{len(features_df.columns)} features"
                )
                
                # Display feature summary
                st.subheader("Feature Summary")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Cycles", len(features_df))
                with col2:
                    st.metric("Features", len([c for c in features_df.columns 
                                                if c not in ['Cooler_Condition', 'Valve_Condition', 
                                                             'Pump_Leakage', 'Accumulator_Pressure', 'Stable_Flag']]))
                with col3:
                    st.metric("Targets", 5)
                
                # Display sample of features
                st.subheader("Feature Sample")
                st.dataframe(features_df.head(10), use_container_width=True)
                
                # Store in session state
                st.session_state['features_df'] = features_df
                
                return features_df
                
        except Exception as e:
            st.error(f"❌ Error computing features: {str(e)}")
            return None
    
    # Return existing features if available
    if 'features_df' in st.session_state:
        return st.session_state['features_df']
    
    return None
