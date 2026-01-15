"""
Health dashboard component for Streamlit app.

This component displays health status indicators for the 4 main components.
"""

from typing import Optional

import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def render_health_dashboard(
    predictions: Optional[pd.DataFrame] = None,
    targets: Optional[pd.DataFrame] = None
) -> None:
    """
    Render health dashboard component in Streamlit.
    
    Args:
        predictions: DataFrame with model predictions
        targets: Optional DataFrame with true target values for comparison
    """
    st.header("🏥 Component Health Dashboard")
    
    if predictions is None:
        st.info("Load model and generate predictions to view health dashboard")
        return
    
    # Component health indicators
    components = {
        "Cooler": {
            "col": "Cooler_Condition",
            "optimal": 100,
            "warning": 20,
            "critical": 3,
            "unit": "%"
        },
        "Valve": {
            "col": "Valve_Condition",
            "optimal": 100,
            "warning": 90,
            "critical": 73,
            "unit": "%"
        },
        "Pump": {
            "col": "Pump_Leakage",
            "optimal": 0,
            "warning": 1,
            "critical": 2,
            "unit": "level"
        },
        "Accumulator": {
            "col": "Accumulator_Pressure",
            "optimal": 130,
            "warning": 115,
            "critical": 90,
            "unit": "bar"
        }
    }
    
    # Create columns for component cards
    cols = st.columns(4)
    
    for idx, (component_name, component_info) in enumerate(components.items()):
        with cols[idx]:
            values = predictions[component_info["col"]]
            
            # Compute health statistics
            mean_value = values.mean()
            healthy_count = sum(
                (values == component_info["optimal"]) if component_info["col"] != "Pump_Leakage"
                else (values == component_info["optimal"])
            )
            healthy_pct = (healthy_count / len(values)) * 100
            
            # Determine status color
            if component_info["col"] == "Pump_Leakage":
                status_color = "🟢" if mean_value == component_info["optimal"] else "🟡" if mean_value == component_info["warning"] else "🔴"
            else:
                if mean_value >= component_info["optimal"] * 0.95:
                    status_color = "🟢"
                elif mean_value >= component_info["warning"]:
                    status_color = "🟡"
                else:
                    status_color = "🔴"
            
            # Display metric card
            st.metric(
                label=f"{status_color} {component_name}",
                value=f"{mean_value:.1f} {component_info['unit']}",
                delta=f"{healthy_pct:.1f}% healthy"
            )
    
    # Detailed component analysis
    st.subheader("Component Health Distribution")
    
    selected_component = st.selectbox(
        "Select Component",
        options=list(components.keys())
    )
    
    component_info = components[selected_component]
    values = predictions[component_info["col"]]
    
    # Create histogram
    fig = go.Figure(data=[
        go.Histogram(
            x=values,
            nbinsx=30,
            marker_color='steelblue',
            opacity=0.7
        )
    ])
    
    # Add reference lines
    fig.add_vline(
        x=component_info["optimal"],
        line_dash="dash",
        line_color="green",
        annotation_text="Optimal"
    )
    if component_info["col"] != "Pump_Leakage":
        fig.add_vline(
            x=component_info["warning"],
            line_dash="dash",
            line_color="orange",
            annotation_text="Warning"
        )
        fig.add_vline(
            x=component_info["critical"],
            line_dash="dash",
            line_color="red",
            annotation_text="Critical"
        )
    
    fig.update_layout(
        title=f"{selected_component} Health Distribution",
        xaxis_title=f"{component_info['col']} ({component_info['unit']})",
        yaxis_title="Frequency",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Comparison with true values if available
    if targets is not None and component_info["col"] in targets.columns:
        st.subheader("Prediction vs True Values")
        
        comparison_df = pd.DataFrame({
            "Predicted": predictions[component_info["col"]],
            "True": targets[component_info["col"]]
        })
        
        st.dataframe(comparison_df.head(20), use_container_width=True)
