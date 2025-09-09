"""
Moduł do tworzenia nowych cech (feature engineering)
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def prepare_clustering_df(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """
    Przygotowuje dane do klasteryzacji
    
    Args:
        df (pd.DataFrame): Dane wejściowe
        
    Returns:
        Tuple[np.ndarray, List[str]]: Macierz cech po StandardScaler i nazwy cech meta
    """
    print("🔧 Przygotowywanie danych do klasteryzacji...")
    
    # Wybierz cechy numeryczne
    numeric_features = [
        'Age', 'Income', 'Recency', 'KidsTotal', 'TotalSpend',
        'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases',
        'NumWebVisitsMonth', 'AcceptedCampaignsTotal'
    ]
    
    # Sprawdź które cechy istnieją w danych
    available_numeric = [col for col in numeric_features if col in df.columns]
    print(f"📊 Znaleziono {len(available_numeric)} cech numerycznych: {available_numeric}")
    
    # Wybierz cechy kategoryczne
    categorical_features = ['Education', 'Marital_Status']
    available_categorical = [col for col in categorical_features if col in df.columns]
    print(f"📊 Znaleziono {len(available_categorical)} cech kategorycznych: {available_categorical}")
    
    # Przygotuj dane
    df_clustering = df[available_numeric + available_categorical].copy()
    
    # Uzupełnij braki medianą dla cech numerycznych
    for col in available_numeric:
        if df_clustering[col].isnull().any():
            median_val = df_clustering[col].median()
            df_clustering[col] = df_clustering[col].fillna(median_val)
            print(f"💰 Uzupełniono braki w {col} medianą: {median_val:.2f}")
    
    # One-hot encoding dla cech kategorycznych
    if available_categorical:
        df_encoded = pd.get_dummies(df_clustering, columns=available_categorical, prefix=available_categorical)
        print(f"🔤 Wykonano one-hot encoding dla {len(available_categorical)} cech kategorycznych")
    else:
        df_encoded = df_clustering.copy()
    
    # Nazwy cech meta (oryginalne nazwy przed one-hot encoding)
    meta_cols = available_numeric + available_categorical
    
    # StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded)
    
    print(f"✅ Przygotowano macierz {X_scaled.shape[0]}x{X_scaled.shape[1]} do klasteryzacji")
    
    return X_scaled, meta_cols

def prepare_modeling_df(df: pd.DataFrame, target_col: str = 'Response', test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Przygotowuje dane do modelowania
    
    Args:
        df (pd.DataFrame): Dane wejściowe
        target_col (str): Nazwa kolumny target
        test_size (float): Rozmiar zbioru testowego
        random_state (int): Seed dla reprodukowalności
        
    Returns:
        Tuple: X_train, X_test, y_train, y_test, feature_names
    """
    print("🔧 Przygotowywanie danych do modelowania...")
    
    # Sprawdź czy target istnieje
    if target_col not in df.columns:
        raise ValueError(f"❌ Kolumna target '{target_col}' nie istnieje w danych")
    
    # Wybierz cechy do modelowania
    feature_groups = {
        'demografia': ['Age', 'Income', 'KidsTotal'],
        'wydatki': ['TotalSpend', 'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds'],
        'kanaly': ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumWebVisitsMonth'],
        'recency': ['Recency'],
        'complain': ['Complain'],
        'accepted_totals': ['AcceptedCampaignsTotal']
    }
    
    # Zbierz wszystkie cechy
    all_features = []
    for group, features in feature_groups.items():
        available_features = [col for col in features if col in df.columns]
        all_features.extend(available_features)
        print(f"📊 Grupa '{group}': {len(available_features)} cech - {available_features}")
    
    # Dodaj cechy kategoryczne
    categorical_features = ['Education', 'Marital_Status']
    available_categorical = [col for col in categorical_features if col in df.columns]
    all_features.extend(available_categorical)
    
    # Usuń duplikaty i target
    all_features = list(set(all_features))
    if target_col in all_features:
        all_features.remove(target_col)
    
    print(f"📊 Łącznie {len(all_features)} cech do modelowania")
    
    # Przygotuj dane
    X = df[all_features].copy()
    y = df[target_col]
    
    # Usuń wiersze z brakującymi wartościami w target
    mask = y.notna()
    X = X[mask]
    y = y[mask]
    
    print(f"📊 Po usunięciu braków w target: {len(X)} wierszy")
    
    # Podział na train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"📊 Podział danych: train={len(X_train)}, test={len(X_test)}")
    
    # Pipeline dla przetwarzania
    # Cechy numeryczne
    numeric_features = [col for col in all_features if col not in available_categorical]
    # Cechy kategoryczne
    categorical_features = [col for col in all_features if col in available_categorical]
    
    # Transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # Fit i transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Nazwy cech po przetworzeniu
    feature_names = numeric_features.copy()
    if categorical_features:
        # Pobierz nazwy cech z OneHotEncoder
        cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
        feature_names.extend(cat_feature_names)
    
    print(f"✅ Przygotowano dane: train={X_train_processed.shape}, test={X_test_processed.shape}")
    print(f"✅ Nazwy cech: {len(feature_names)} cech")
    
    return X_train_processed, X_test_processed, y_train, y_test, feature_names

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tworzy nowe cechy na podstawie istniejących danych (zachowana dla kompatybilności)
    
    Args:
        df (pd.DataFrame): Surowe dane
        
    Returns:
        pd.DataFrame: Dane z nowymi cechami
    """
    df_features = df.copy()
    
    print("🔧 Tworzenie nowych cech...")
    
    # 1. Oblicz wiek
    if 'Year_Birth' in df_features.columns:
        current_year = datetime.now().year
        df_features['Age'] = current_year - df_features['Year_Birth']
        print("✅ Dodano cechę: Age")
    
    # 2. Oblicz całkowite wydatki
    spend_columns = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    available_spend_cols = [col for col in spend_columns if col in df_features.columns]
    
    if available_spend_cols:
        df_features['TotalSpend'] = df_features[available_spend_cols].sum(axis=1)
        print(f"✅ Dodano cechę: TotalSpend (z {len(available_spend_cols)} kolumn)")
    
    # 3. Oblicz całkowitą liczbę dzieci
    kids_columns = ['Kidhome', 'Teenhome']
    available_kids_cols = [col for col in kids_columns if col in df_features.columns]
    
    if available_kids_cols:
        df_features['KidsTotal'] = df_features[available_kids_cols].sum(axis=1)
        print(f"✅ Dodano cechę: KidsTotal (z {len(available_kids_cols)} kolumn)")
    
    # 4. Oblicz zaakceptowane kampanie
    campaign_columns = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5']
    available_campaign_cols = [col for col in campaign_columns if col in df_features.columns]
    
    if available_campaign_cols:
        df_features['AcceptedCampaignsTotal'] = df_features[available_campaign_cols].sum(axis=1)
        print(f"✅ Dodano cechę: AcceptedCampaignsTotal (z {len(available_campaign_cols)} kolumn)")
    
    print(f"🎉 Utworzono {len(df_features.columns) - len(df.columns)} nowych cech")
    
    return df_features

def get_feature_importance(feature_names: List[str], importance_scores: np.ndarray) -> pd.DataFrame:
    """
    Tworzy DataFrame z ważnością cech
    
    Args:
        feature_names (List[str]): Nazwy cech
        importance_scores (np.ndarray): Wartości ważności
        
    Returns:
        pd.DataFrame: DataFrame z ważnością cech
    """
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance_scores
    }).sort_values('Importance', ascending=False)
    
    return importance_df