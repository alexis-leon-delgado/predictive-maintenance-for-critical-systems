"""
Machine learning models for predictive maintenance.

This module provides model classes for multi-target prediction of
hydraulic system component health states.
"""

# Imports are done lazily to avoid circular imports
__all__ = [
    "BaseModel",
    "MultiTargetModel",
    "XGBoostMaintenanceModel",
]
