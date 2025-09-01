# src/__init__.py

"""
Lung Cancer Survival Prediction Package

This package contains modules for data processing, modeling, and visualization
for the Lung Cancer Survival Prediction project.
"""

__version__ = "1.0.0"


from .data_processing import load_config, load_data, preprocess_data, split_and_scale_data
from .modeling import train_models, evaluate_model, save_model
from .visualization import (
    plot_correlation_matrix, 
    plot_feature_importance, 
    plot_confusion_matrix, 
    plot_survival_distribution,
    plot_roc_curve,
    plot_numeric_features_distributions,
    create_visualizations
)

__all__ = [
    'load_config',
    'load_data',
    'preprocess_data',
    'split_and_scale_data',
    'train_models',
    'evaluate_model',
    'save_model',
    'plot_correlation_matrix',
    'plot_feature_importance',
    'plot_confusion_matrix',
    'plot_survival_distribution',
    'plot_roc_curve',
    'plot_numeric_features_distributions',
    'create_visualizations'
]

__description__ = "A machine learning package for predicting lung cancer survival using patient clinical data"

# Author information
__author__ = "Your Name"
__email__ = "your.email@example.com"

print(f"Initializing Lung Cancer Survival Prediction Package v{__version__}")