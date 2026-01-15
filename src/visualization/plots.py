"""
Visualization utilities for sensor data and model analysis.

This module provides plotting functions for exploring sensor behavior,
feature distributions, correlations, and model performance metrics.
Uses Plotly for interactive plots and Matplotlib for static plots.
"""

from typing import Dict, List, Optional
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

# Configure matplotlib style
plt.style.use('ggplot')
sns.set_palette("husl")


def plot_sensor_comparison(
    sensor_data: Dict[str, pd.DataFrame],
    cycle_idx: int = 0,
    sensors_to_plot: Optional[List[str]] = None,
    interactive: bool = True,
    save_path: Optional[Path] = None
) -> go.Figure:
    """
    Compare multiple sensors for a single cycle.
    
    This function visualizes sensor behavior across different sensors
    for one operating cycle, helping to understand system dynamics and
    sensor relationships.
    
    Args:
        sensor_data: Dictionary mapping sensor names to DataFrames
        cycle_idx: Index of cycle to visualize (default: 0)
        sensors_to_plot: List of sensor names to plot. If None, plots all.
        interactive: If True, returns Plotly figure; if False, uses Matplotlib
        save_path: Optional path to save the figure
        
    Returns:
        Plotly Figure (if interactive=True) or None (if interactive=False)
    """
    if sensors_to_plot is None:
        sensors_to_plot = list(sensor_data.keys())
    
    if interactive:
        fig = make_subplots(
            rows=len(sensors_to_plot),
            cols=1,
            subplot_titles=sensors_to_plot,
            vertical_spacing=0.05
        )
        
        for idx, sensor_name in enumerate(sensors_to_plot):
            if sensor_name not in sensor_data:
                continue
            
            df = sensor_data[sensor_name]
            if cycle_idx >= len(df):
                continue
            
            # Get time axis based on number of points
            num_points = df.shape[1]
            time_axis = np.linspace(0, 60, num_points)
            values = df.iloc[cycle_idx, :].values
            
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=values,
                    mode='lines',
                    name=sensor_name,
                    line=dict(width=2)
                ),
                row=idx + 1,
                col=1
            )
        
        fig.update_xaxes(title_text="Time (seconds)")
        fig.update_yaxes(title_text="Sensor Value")
        fig.update_layout(
            height=300 * len(sensors_to_plot),
            title_text=f"Sensor Comparison - Cycle {cycle_idx}",
            showlegend=False
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    
    else:
        # Matplotlib version
        fig, axes = plt.subplots(
            len(sensors_to_plot), 1,
            figsize=(14, 4 * len(sensors_to_plot)),
            sharex=True
        )
        
        if len(sensors_to_plot) == 1:
            axes = [axes]
        
        for idx, sensor_name in enumerate(sensors_to_plot):
            if sensor_name not in sensor_data:
                continue
            
            df = sensor_data[sensor_name]
            if cycle_idx >= len(df):
                continue
            
            num_points = df.shape[1]
            time_axis = np.linspace(0, 60, num_points)
            values = df.iloc[cycle_idx, :].values
            
            axes[idx].plot(time_axis, values, linewidth=2)
            axes[idx].set_ylabel(f"{sensor_name} Value")
            axes[idx].set_title(f"{sensor_name} - Cycle {cycle_idx}")
            axes[idx].grid(True)
        
        axes[-1].set_xlabel("Time (seconds)")
        fig.suptitle(f"Sensor Comparison - Cycle {cycle_idx}", fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return None


def plot_feature_distributions(
    features_df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None,
    n_features: int = 9,
    interactive: bool = True,
    save_path: Optional[Path] = None
) -> go.Figure:
    """
    Plot feature distributions grouped by target class.
    
    This function helps understand how features differ across target
    classes, which is useful for feature selection and model interpretation.
    
    Args:
        features_df: DataFrame with features and target column
        target_col: Name of target column to group by
        feature_cols: List of feature columns to plot. If None, selects top N.
        n_features: Number of features to plot if feature_cols is None
        interactive: If True, returns Plotly figure; if False, uses Matplotlib
        save_path: Optional path to save the figure
        
    Returns:
        Plotly Figure (if interactive=True) or None (if interactive=False)
    """
    if target_col not in features_df.columns:
        raise ValueError(f"Target column {target_col} not found in DataFrame")
    
    # Select features to plot
    if feature_cols is None:
        # Select first n_features that are not targets
        all_cols = features_df.columns.tolist()
        feature_cols = [
            col for col in all_cols 
            if col != target_col and col not in ["Cooler_Condition", "Valve_Condition", 
                                                  "Pump_Leakage", "Accumulator_Pressure", "Stable_Flag"]
        ][:n_features]
    
    if interactive:
        # Create subplots
        n_cols = 3
        n_rows = (len(feature_cols) + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=feature_cols,
            vertical_spacing=0.1
        )
        
        for idx, feature in enumerate(feature_cols):
            row = idx // n_cols + 1
            col = idx % n_cols + 1
            
            # Group by target and plot distributions
            for target_value in sorted(features_df[target_col].unique()):
                data = features_df[features_df[target_col] == target_value][feature]
                
                fig.add_trace(
                    go.Histogram(
                        x=data,
                        name=f"{target_col}={target_value}",
                        opacity=0.7,
                        nbinsx=30
                    ),
                    row=row,
                    col=col
                )
            
            if idx == 0:
                fig.update_xaxes(title_text=feature, row=row, col=col)
            else:
                fig.update_xaxes(title_text=feature, row=row, col=col, showticklabels=False)
        
        fig.update_layout(
            height=300 * n_rows,
            title_text=f"Feature Distributions by {target_col}",
            showlegend=True
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    
    else:
        # Matplotlib version
        n_cols = 3
        n_rows = (len(feature_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for idx, feature in enumerate(feature_cols):
            for target_value in sorted(features_df[target_col].unique()):
                data = features_df[features_df[target_col] == target_value][feature]
                axes[idx].hist(data, alpha=0.7, label=f"{target_col}={target_value}", bins=30)
            
            axes[idx].set_xlabel(feature)
            axes[idx].set_ylabel("Frequency")
            axes[idx].set_title(feature)
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(feature_cols), len(axes)):
            axes[idx].axis('off')
        
        fig.suptitle(f"Feature Distributions by {target_col}", fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return None


def plot_correlation_heatmap(
    features_df: pd.DataFrame,
    target_cols: Optional[List[str]] = None,
    feature_sample: Optional[int] = None,
    interactive: bool = True,
    save_path: Optional[Path] = None
) -> go.Figure:
    """
    Plot correlation heatmap of features and targets.
    
    This function visualizes correlations between features and target
    variables, helping identify important features and multicollinearity.
    
    Args:
        features_df: DataFrame with features and targets
        target_cols: List of target columns to include. If None, uses all targets.
        feature_sample: If not None, randomly sample this many features
        interactive: If True, returns Plotly figure; if False, uses Matplotlib
        save_path: Optional path to save the figure
        
    Returns:
        Plotly Figure (if interactive=True) or None (if interactive=False)
    """
    from src.config import TARGET_COLUMNS
    
    if target_cols is None:
        target_cols = [col for col in TARGET_COLUMNS if col in features_df.columns]
    
    # Select features (exclude targets)
    feature_cols = [
        col for col in features_df.columns 
        if col not in target_cols
    ]
    
    # Sample features if requested
    if feature_sample and len(feature_cols) > feature_sample:
        feature_cols = np.random.choice(feature_cols, feature_sample, replace=False).tolist()
    
    # Compute correlation matrix
    cols_to_corr = feature_cols + target_cols
    corr_matrix = features_df[cols_to_corr].corr()
    
    if interactive:
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmid=0,
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title="Feature-Target Correlation Heatmap",
            width=1000,
            height=800
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    
    else:
        # Matplotlib version
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            corr_matrix,
            annot=False,
            cmap='RdBu_r',
            center=0,
            square=True,
            ax=ax
        )
        ax.set_title("Feature-Target Correlation Heatmap", fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return None


def plot_model_performance(
    metrics: Dict[str, Dict[str, float]],
    metric_name: str = "accuracy",
    interactive: bool = True,
    save_path: Optional[Path] = None
) -> go.Figure:
    """
    Plot model performance metrics across targets.
    
    This function visualizes model performance for each target variable,
    making it easy to identify which targets are easier/harder to predict.
    
    Args:
        metrics: Dictionary of {target: {metric: value}}
        metric_name: Name of metric to plot (e.g., 'accuracy', 'f1_score', 'r2_score')
        interactive: If True, returns Plotly figure; if False, uses Matplotlib
        save_path: Optional path to save the figure
        
    Returns:
        Plotly Figure (if interactive=True) or None (if interactive=False)
    """
    targets = list(metrics.keys())
    values = [metrics[target].get(metric_name, 0.0) for target in targets]
    
    if interactive:
        fig = go.Figure(data=[
            go.Bar(
                x=targets,
                y=values,
                marker_color='steelblue',
                text=[f"{v:.4f}" for v in values],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title=f"Model Performance: {metric_name}",
            xaxis_title="Target Variable",
            yaxis_title=metric_name,
            height=500
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    
    else:
        # Matplotlib version
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(targets, values, color='steelblue', alpha=0.7)
        ax.set_xlabel("Target Variable")
        ax.set_ylabel(metric_name)
        ax.set_title(f"Model Performance: {metric_name}")
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.4f}", ha='center', va='bottom')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return None
