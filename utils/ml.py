"""
Machine Learning utilities for Customer Personality Analysis
Zawiera funkcje do trenowania modeli, oceny i interpretacji
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, List
import warnings
warnings.filterwarnings('ignore')

# Clustering
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_score, recall_score, f1_score, roc_curve
)
import xgboost as xgb

# SHAP
import shap

def train_kmeans(X: pd.DataFrame, k: int) -> Tuple[Any, np.ndarray, float]:
    """
    Trenuje model K-Means i zwraca model, etykiety klastrów i silhouette score
    
    Args:
        X: DataFrame z cechami do klasteryzacji
        k: Liczba klastrów
        
    Returns:
        model: Wytrenowany model K-Means
        labels: Etykiety klastrów
        silhouette: Silhouette score
    """
    try:
        # Trenowanie modelu K-Means
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        
        # Obliczenie silhouette score
        silhouette = silhouette_score(X, labels)
        
        return model, labels, silhouette
        
    except Exception as e:
        print(f"Błąd podczas trenowania K-Means: {str(e)}")
        return None, None, 0.0

def pca_2d(X: pd.DataFrame) -> Tuple[np.ndarray, Any]:
    """
    Redukuje wymiary do 2D używając PCA
    
    Args:
        X: DataFrame z cechami
        
    Returns:
        X_2d: Dane w 2D
        pca_obj: Obiekt PCA
    """
    try:
        # PCA do 2D
        pca = PCA(n_components=2, random_state=42)
        X_2d = pca.fit_transform(X)
        
        return X_2d, pca
        
    except Exception as e:
        print(f"Błąd podczas PCA: {str(e)}")
        return None, None

def train_models_classification(X_train: pd.DataFrame, y_train: pd.Series, 
                               X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """
    Trenuje 3 modele klasyfikacji i zwraca metryki + predykcje
    
    Args:
        X_train: Dane treningowe (cechy)
        y_train: Dane treningowe (target)
        X_test: Dane testowe (cechy)
        y_test: Dane testowe (target)
        
    Returns:
        Dict z wynikami wszystkich modeli
    """
    results = {}
    
    # Definicja modeli
    models = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
        'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    }
    
    for name, model in models.items():
        try:
            # Trenowanie modelu
            model.fit(X_train, y_train)
            
            # Predykcje
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Metryki
            auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0.0
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # ROC Curve
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba) if y_pred_proba is not None else (None, None, None)
            
            results[name] = {
                'model': model,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'auc': auc,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'confusion_matrix': cm,
                'fpr': fpr,
                'tpr': tpr,
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
            
        except Exception as e:
            print(f"Błąd podczas trenowania {name}: {str(e)}")
            results[name] = {
                'model': None,
                'y_pred': None,
                'y_pred_proba': None,
                'auc': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'confusion_matrix': None,
                'fpr': None,
                'tpr': None,
                'classification_report': None
            }
    
    return results

def compute_shap(model: Any, X_sample: pd.DataFrame, max_samples: int = 100) -> Tuple[np.ndarray, List[str]]:
    """
    Oblicza wartości SHAP i zwraca top cechy
    
    Args:
        model: Wytrenowany model (XGBoost, LightGBM, RandomForest)
        X_sample: Próbka danych do analizy SHAP
        max_samples: Maksymalna liczba próbek do analizy
        
    Returns:
        shap_values: Wartości SHAP
        top_features: Lista top cech według mean absolute SHAP
    """
    try:
        # Ograniczenie liczby próbek dla wydajności
        if len(X_sample) > max_samples:
            X_sample = X_sample.sample(n=max_samples, random_state=42)
        
        # Sprawdzenie czy model obsługuje SHAP
        if hasattr(model, 'predict_proba'):
            # Dla XGBoost, LightGBM, RandomForest
            if hasattr(model, 'get_booster'):  # XGBoost
                explainer = shap.TreeExplainer(model)
            else:  # RandomForest, LightGBM
                explainer = shap.TreeExplainer(model)
            
            # Obliczenie wartości SHAP
            shap_values = explainer.shap_values(X_sample)
            
            # Jeśli model ma wiele klas, weź wartości dla klasy 1
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            
            # Obliczenie mean absolute SHAP dla każdej cechy
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
            # Top cechy
            feature_names = X_sample.columns.tolist()
            top_features = [feature_names[i] for i in np.argsort(mean_abs_shap)[::-1]]
            
            return shap_values, top_features
            
        else:
            print("Model nie obsługuje SHAP")
            return None, []
            
    except Exception as e:
        print(f"Błąd podczas obliczania SHAP: {str(e)}")
        return None, []

def get_best_model(results: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    Zwraca najlepszy model na podstawie AUC score
    
    Args:
        results: Wyniki z train_models_classification
        
    Returns:
        best_name: Nazwa najlepszego modelu
        best_results: Wyniki najlepszego modelu
    """
    best_auc = 0.0
    best_name = None
    best_results = None
    
    for name, result in results.items():
        if result['auc'] > best_auc:
            best_auc = result['auc']
            best_name = name
            best_results = result
    
    return best_name, best_results

def create_model_comparison_table(results: Dict[str, Any]) -> pd.DataFrame:
    """
    Tworzy tabelę porównawczą modeli
    
    Args:
        results: Wyniki z train_models_classification
        
    Returns:
        DataFrame z porównaniem modeli
    """
    comparison_data = []
    
    for name, result in results.items():
        comparison_data.append({
            'Model': name,
            'AUC': f"{result['auc']:.3f}",
            'Precision': f"{result['precision']:.3f}",
            'Recall': f"{result['recall']:.3f}",
            'F1-Score': f"{result['f1']:.3f}"
        })
    
    return pd.DataFrame(comparison_data)

def get_top_features_shap(shap_values: np.ndarray, feature_names: List[str], top_n: int = 10) -> pd.DataFrame:
    """
    Tworzy DataFrame z top cechami według SHAP
    
    Args:
        shap_values: Wartości SHAP
        feature_names: Nazwy cech
        top_n: Liczba top cech
        
    Returns:
        DataFrame z top cechami
    """
    if shap_values is None:
        return pd.DataFrame()
    
    # Obliczenie mean absolute SHAP
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    # Top cechy
    top_indices = np.argsort(mean_abs_shap)[::-1][:top_n]
    
    top_features_data = []
    for i in top_indices:
        top_features_data.append({
            'Feature': feature_names[i],
            'Mean_ABS_SHAP': f"{mean_abs_shap[i]:.4f}",
            'Mean_SHAP': f"{shap_values[:, i].mean():.4f}",
            'Std_SHAP': f"{shap_values[:, i].std():.4f}"
        })
    
    return pd.DataFrame(top_features_data)

def validate_data_for_ml(X: pd.DataFrame, y: pd.Series = None) -> bool:
    """
    Waliduje dane przed trenowaniem modeli ML
    
    Args:
        X: Dane wejściowe
        y: Target (opcjonalny)
        
    Returns:
        bool: True jeśli dane są poprawne
    """
    try:
        # Sprawdzenie czy X nie jest pusty
        if X.empty:
            print("Błąd: Dane wejściowe są puste")
            return False
        
        # Sprawdzenie czy nie ma NaN
        if X.isnull().any().any():
            print("Ostrzeżenie: Dane zawierają wartości NaN")
        
        # Sprawdzenie czy y nie jest pusty (jeśli podany)
        if y is not None and y.empty:
            print("Błąd: Target jest pusty")
            return False
        
        # Sprawdzenie czy y nie ma NaN (jeśli podany)
        if y is not None and y.isnull().any():
            print("Ostrzeżenie: Target zawiera wartości NaN")
        
        return True
        
    except Exception as e:
        print(f"Błąd podczas walidacji danych: {str(e)}")
        return False