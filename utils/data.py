"""
Moduł do ładowania i przetwarzania danych
"""

from pathlib import Path
import pandas as pd
import numpy as np
import os
from typing import Optional, Tuple
from datetime import datetime

def load_data(file_path: str = "data/marketing_campaign.csv") -> pd.DataFrame:
    """
    Ładuje dane z pliku CSV z automatycznym wykrywaniem separatora
    
    Args:
        file_path (str): Ścieżka do pliku CSV
        
    Returns:
        pd.DataFrame: Załadowane i oczyszczone dane
    """
    try:
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"❌ Brak pliku: {p}")

        # 1) próba z automatycznym snifferem
        try:
            df = pd.read_csv(p, sep=None, engine="python")
            print(f"✅ Załadowano {len(df)} wierszy i {len(df.columns)} kolumn (auto-detekcja)")
        except Exception:
            df = pd.read_csv(p)
            print(f"✅ Załadowano {len(df)} wierszy i {len(df.columns)} kolumn (domyślny separator)")

        # 2) fallback gdy wczytało jedną kolumnę
        if df.shape[1] == 1:
            for sep in ("\t", ";", ",", "|"):
                try:
                    tmp = pd.read_csv(p, sep=sep)
                    if tmp.shape[1] > 1:
                        df = tmp
                        print(f"✅ Poprawiono separator na: '{sep}' - {len(df)} wierszy i {len(df.columns)} kolumn")
                        break
                except:
                    continue

        # Walidacja podstawowa
        if df.empty:
            raise ValueError("❌ Plik CSV jest pusty")
        
        # Sprawdź wymagane kolumny
        required_columns = [
            'Year_Birth', 'Education', 'Marital_Status', 'Income', 
            'Kidhome', 'Teenhome', 'Dt_Customer', 'Recency',
            'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts',
            'MntSweetProducts', 'MntGoldProds', 'NumDealsPurchases',
            'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases',
            'NumWebVisitsMonth', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5',
            'AcceptedCmp1', 'AcceptedCmp2', 'Complain', 'Z_CostContact', 'Z_Revenue',
            'Response'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"❌ Brakuje wymaganych kolumn: {', '.join(missing_columns)}")

        # porządek w nagłówkach
        df.columns = (
            df.columns.str.strip()
                      .str.replace(r"\s+", "_", regex=True)
                      .str.replace(r"[.]", "_", regex=True)
        )
        
        # Parsuj Dt_Customer do datetime
        if 'Dt_Customer' in df.columns:
            df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], errors='coerce')
            print("✅ Sparsowano Dt_Customer do datetime")
        
        print("✅ Podstawowe czyszczenie danych zakończone")
        return df
        
    except Exception as e:
        print(f"❌ Błąd podczas ładowania danych: {str(e)}")
        raise

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Wykonuje podstawowe czyszczenie danych
    
    Args:
        df (pd.DataFrame): Surowe dane
        
    Returns:
        pd.DataFrame: Oczyszczone dane
    """
    df_clean = df.copy()
    
    print("🔧 Rozpoczynam podstawowe czyszczenie danych...")
    
    # Usuń duplikaty
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    removed_duplicates = initial_rows - len(df_clean)
    
    if removed_duplicates > 0:
        print(f"🗑️ Usunięto {removed_duplicates} duplikatów")
    
    # Uzupełnij braki w Income medianą
    if 'Income' in df_clean.columns:
        income_median = df_clean['Income'].median()
        df_clean['Income'] = df_clean['Income'].fillna(income_median)
        print(f"💰 Uzupełniono braki w Income medianą: {income_median:.0f}")
    
    # Dodaj Age = current_year - Year_Birth
    if 'Year_Birth' in df_clean.columns:
        current_year = datetime.now().year
        df_clean['Age'] = current_year - df_clean['Year_Birth']
        print(f"👤 Dodano Age (obliczone z Year_Birth, current_year={current_year})")
    
    # Dodaj TotalSpend
    spend_columns = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    available_spend_cols = [col for col in spend_columns if col in df_clean.columns]
    
    if available_spend_cols:
        df_clean['TotalSpend'] = df_clean[available_spend_cols].sum(axis=1)
        print(f"💳 Dodano TotalSpend (suma z {len(available_spend_cols)} kolumn wydatków)")
    
    # Dodaj KidsTotal
    kids_columns = ['Kidhome', 'Teenhome']
    available_kids_cols = [col for col in kids_columns if col in df_clean.columns]
    
    if available_kids_cols:
        df_clean['KidsTotal'] = df_clean[available_kids_cols].sum(axis=1)
        print(f"👶 Dodano KidsTotal (suma z {len(available_kids_cols)} kolumn dzieci)")
    
    # Dodaj AcceptedCampaignsTotal
    campaign_columns = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5']
    available_campaign_cols = [col for col in campaign_columns if col in df_clean.columns]
    
    if available_campaign_cols:
        df_clean['AcceptedCampaignsTotal'] = df_clean[available_campaign_cols].sum(axis=1)
        print(f"📧 Dodano AcceptedCampaignsTotal (suma z {len(available_campaign_cols)} kampanii)")
    
    print("✅ Podstawowe czyszczenie danych zakończone")
    return df_clean

def get_data_info(df: pd.DataFrame) -> dict:
    """
    Zwraca podstawowe informacje o danych
    
    Args:
        df (pd.DataFrame): Dane do analizy
        
    Returns:
        dict: Słownik z informacjami o danych
    """
    info = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2  # MB
    }
    
    return info

def save_processed_data(df: pd.DataFrame, file_path: str) -> bool:
    """
    Zapisuje przetworzone dane do pliku
    
    Args:
        df (pd.DataFrame): Dane do zapisania
        file_path (str): Ścieżka do pliku
        
    Returns:
        bool: True jeśli zapis się powiódł
    """
    try:
        df.to_csv(file_path, index=False)
        print(f"✅ Dane zapisane do {file_path}")
        return True
    except Exception as e:
        print(f"❌ Błąd podczas zapisywania: {str(e)}")
        return False
