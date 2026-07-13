"""
Machine Learning module for HireSense AI.

Contains the dataset interface, feature engineering, model training
pipeline, and saved model artifacts. Every public symbol is importable
from `app.ml` directly.
"""

from app.ml.dataset import DatasetProvider, SyntheticDatasetProvider
from app.ml.feature_engineering import FeatureExtractor

__all__ = [
    "DatasetProvider",
    "SyntheticDatasetProvider",
    "FeatureExtractor",
]