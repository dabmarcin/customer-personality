"""
Utils package for Customer Personality Analysis
Zawiera moduły do przetwarzania danych, inżynierii cech, wizualizacji i machine learning
"""

from .data import load_data, basic_clean
from .features import prepare_clustering_df, prepare_modeling_df
from .viz import (
    plot_age_histogram, plot_income_histogram, plot_spending_correlation_heatmap,
    plot_purchase_channels_bar, plot_recency_distribution, plot_age_income_scatter,
    plot_education_distribution, plot_marital_status_distribution,
    plot_total_spend_by_education, plot_campaign_acceptance_rates
)
from .ml import (
    train_kmeans, pca_2d, train_models_classification, compute_shap,
    get_best_model, create_model_comparison_table, get_top_features_shap,
    validate_data_for_ml
)

__all__ = [
    # Data functions
    'load_data', 'basic_clean',
    
    # Feature engineering
    'prepare_clustering_df', 'prepare_modeling_df',
    
    # Visualization
    'plot_age_histogram', 'plot_income_histogram', 'plot_spending_correlation_heatmap',
    'plot_purchase_channels_bar', 'plot_recency_distribution', 'plot_age_income_scatter',
    'plot_education_distribution', 'plot_marital_status_distribution',
    'plot_total_spend_by_education', 'plot_campaign_acceptance_rates',
    
    # Machine Learning
    'train_kmeans', 'pca_2d', 'train_models_classification', 'compute_shap',
    'get_best_model', 'create_model_comparison_table', 'get_top_features_shap',
    'validate_data_for_ml'
]

__version__ = "1.0.0"
__author__ = "Customer Analysis Team"
