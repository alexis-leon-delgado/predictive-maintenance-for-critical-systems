"""
Data loader component for Streamlit app.

This component provides UI for loading and displaying sensor data.
"""

from pathlib import Path
from typing import Dict, Optional

import streamlit as st
import pandas as pd

from src.ingestion.loader import HydraulicDataLoader


def render_data_loader(data_path: Path) -> Optional[Dict[str, pd.DataFrame]]:
    """
    Render data loader component in Streamlit.
    
    Args:
        data_path: Path to raw data directory
        
    Returns:
        Dictionary of sensor DataFrames if data loaded successfully, None otherwise
    """
    st.header("📊 Data Loader")
    
    if st.button("Load Sensor Data"):
        try:
            with st.spinner("Loading sensor data..."):
                loader = HydraulicDataLoader(data_path)
                sensor_data = loader.load_all_sensors()
                
                st.success(f"✅ Loaded {len(sensor_data)} sensors")
                
                # Display sensor summary
                st.subheader("Sensor Summary")
                summary_data = []
                for sensor_name, df in sensor_data.items():
                    summary_data.append({
                        "Sensor": sensor_name,
                        "Shape": f"{df.shape[0]} × {df.shape[1]}",
                        "Cycles": df.shape[0],
                        "Points/Cycle": df.shape[1]
                    })
                
                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True)
                
                # Store in session state
                st.session_state['sensor_data'] = sensor_data
                
                return sensor_data
                
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")
            return None
    
    # Return existing data if available
    if 'sensor_data' in st.session_state:
        return st.session_state['sensor_data']
    
    return None
