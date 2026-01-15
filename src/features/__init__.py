"""
Feature engineering module for cycle-level feature extraction.

This module provides classes for transforming raw time-series sensor data
into aggregated statistical features per operating cycle.
"""

# Imports are done lazily to avoid circular imports
__all__ = ["CycleFeaturizer", "FeaturePipeline"]
