"""
Moduł do wizualizacji danych
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Any

def plot_age_histogram(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy histogram wieku
    
    Args:
        df (pd.DataFrame): Dane z kolumną Age
        
    Returns:
        go.Figure: Wykres histogramu wieku
    """
    if 'Age' not in df.columns:
        raise ValueError("❌ Kolumna 'Age' nie istnieje w danych")
    
    fig = px.histogram(
        df, 
        x='Age', 
        nbins=30,
        title="Rozkład wieku klientów",
        labels={'Age': 'Wiek (lata)', 'count': 'Liczba klientów'},
        color_discrete_sequence=['#1f77b4']
    )
    
    fig.update_layout(
        xaxis_title="Wiek (lata)",
        yaxis_title="Liczba klientów",
        showlegend=False,
        height=400
    )
    
    return fig

def plot_income_histogram(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy histogram dochodów
    
    Args:
        df (pd.DataFrame): Dane z kolumną Income
        
    Returns:
        go.Figure: Wykres histogramu dochodów
    """
    if 'Income' not in df.columns:
        raise ValueError("❌ Kolumna 'Income' nie istnieje w danych")
    
    fig = px.histogram(
        df, 
        x='Income', 
        nbins=30,
        title="Rozkład dochodów klientów",
        labels={'Income': 'Dochód', 'count': 'Liczba klientów'},
        color_discrete_sequence=['#2ca02c']
    )
    
    fig.update_layout(
        xaxis_title="Dochód",
        yaxis_title="Liczba klientów",
        showlegend=False,
        height=400
    )
    
    return fig

def plot_spending_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy heatmapę korelacji dla wydatków Mnt*
    
    Args:
        df (pd.DataFrame): Dane z kolumnami wydatków
        
    Returns:
        go.Figure: Heatmapa korelacji wydatków
    """
    # Znajdź kolumny z wydatkami
    spending_cols = [col for col in df.columns if col.startswith('Mnt')]
    
    if not spending_cols:
        raise ValueError("❌ Nie znaleziono kolumn z wydatkami (Mnt*)")
    
    # Oblicz macierz korelacji
    corr_matrix = df[spending_cols].corr()
    
    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        title="Korelacja między kategoriami wydatków",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1
    )
    
    fig.update_layout(
        height=500,
        xaxis_title="Kategorie wydatków",
        yaxis_title="Kategorie wydatków"
    )
    
    return fig

def plot_purchase_channels_bar(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy wykres słupkowy kanałów zakupów
    
    Args:
        df (pd.DataFrame): Dane z kolumnami kanałów zakupów
        
    Returns:
        go.Figure: Wykres słupkowy kanałów zakupów
    """
    # Kolumny kanałów zakupów
    channel_cols = ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases']
    available_channels = [col for col in channel_cols if col in df.columns]
    
    if not available_channels:
        raise ValueError("❌ Nie znaleziono kolumn kanałów zakupów")
    
    # Oblicz średnie dla każdego kanału
    channel_means = df[available_channels].mean().reset_index()
    channel_means.columns = ['Kanał', 'Średnia liczba zakupów']
    
    # Mapowanie nazw na polskie
    channel_names = {
        'NumWebPurchases': 'Zakupy online',
        'NumCatalogPurchases': 'Zakupy z katalogu',
        'NumStorePurchases': 'Zakupy w sklepie'
    }
    
    channel_means['Kanał'] = channel_means['Kanał'].map(channel_names)
    
    fig = px.bar(
        channel_means,
        x='Kanał',
        y='Średnia liczba zakupów',
        title="Średnia liczba zakupów według kanałów",
        color='Średnia liczba zakupów',
        color_continuous_scale='viridis'
    )
    
    fig.update_layout(
        xaxis_title="Kanał zakupów",
        yaxis_title="Średnia liczba zakupów",
        height=400,
        showlegend=False
    )
    
    return fig

def plot_recency_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy wykres rozkładu Recency
    
    Args:
        df (pd.DataFrame): Dane z kolumną Recency
        
    Returns:
        go.Figure: Wykres rozkładu Recency
    """
    if 'Recency' not in df.columns:
        raise ValueError("❌ Kolumna 'Recency' nie istnieje w danych")
    
    fig = px.histogram(
        df, 
        x='Recency', 
        nbins=30,
        title="Rozkład Recency (dni od ostatniego zakupu)",
        labels={'Recency': 'Dni od ostatniego zakupu', 'count': 'Liczba klientów'},
        color_discrete_sequence=['#ff7f0e']
    )
    
    fig.update_layout(
        xaxis_title="Dni od ostatniego zakupu",
        yaxis_title="Liczba klientów",
        showlegend=False,
        height=400
    )
    
    return fig

def plot_age_income_scatter(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy wykres rozrzutu Age vs Income
    
    Args:
        df (pd.DataFrame): Dane z kolumnami Age i Income
        
    Returns:
        go.Figure: Wykres rozrzutu Age vs Income
    """
    if 'Age' not in df.columns or 'Income' not in df.columns:
        raise ValueError("❌ Kolumny 'Age' lub 'Income' nie istnieją w danych")
    
    fig = px.scatter(
        df,
        x='Age',
        y='Income',
        title="Wiek vs Dochód klientów",
        labels={'Age': 'Wiek (lata)', 'Income': 'Dochód'},
        color='Income',
        color_continuous_scale='viridis',
        opacity=0.6
    )
    
    fig.update_layout(
        xaxis_title="Wiek (lata)",
        yaxis_title="Dochód",
        height=500
    )
    
    return fig

def plot_education_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy wykres rozkładu wykształcenia
    
    Args:
        df (pd.DataFrame): Dane z kolumną Education
        
    Returns:
        go.Figure: Wykres rozkładu wykształcenia
    """
    if 'Education' not in df.columns:
        raise ValueError("❌ Kolumna 'Education' nie istnieje w danych")
    
    # Policz wartości
    education_counts = df['Education'].value_counts().reset_index()
    education_counts.columns = ['Wykształcenie', 'Liczba klientów']
    
    fig = px.pie(
        education_counts,
        values='Liczba klientów',
        names='Wykształcenie',
        title="Rozkład wykształcenia klientów"
    )
    
    fig.update_layout(
        height=500
    )
    
    return fig

def plot_marital_status_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy wykres rozkładu stanu cywilnego
    
    Args:
        df (pd.DataFrame): Dane z kolumną Marital_Status
        
    Returns:
        go.Figure: Wykres rozkładu stanu cywilnego
    """
    if 'Marital_Status' not in df.columns:
        raise ValueError("❌ Kolumna 'Marital_Status' nie istnieje w danych")
    
    # Policz wartości
    marital_counts = df['Marital_Status'].value_counts().reset_index()
    marital_counts.columns = ['Stan cywilny', 'Liczba klientów']
    
    fig = px.bar(
        marital_counts,
        x='Stan cywilny',
        y='Liczba klientów',
        title="Rozkład stanu cywilnego klientów",
        color='Liczba klientów',
        color_continuous_scale='blues'
    )
    
    fig.update_layout(
        xaxis_title="Stan cywilny",
        yaxis_title="Liczba klientów",
        height=400,
        showlegend=False
    )
    
    return fig

def plot_total_spend_by_education(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy wykres TotalSpend według wykształcenia
    
    Args:
        df (pd.DataFrame): Dane z kolumnami TotalSpend i Education
        
    Returns:
        go.Figure: Box plot TotalSpend według wykształcenia
    """
    if 'TotalSpend' not in df.columns or 'Education' not in df.columns:
        raise ValueError("❌ Kolumny 'TotalSpend' lub 'Education' nie istnieją w danych")
    
    fig = px.box(
        df,
        x='Education',
        y='TotalSpend',
        title="Wydatki według wykształcenia",
        labels={'Education': 'Wykształcenie', 'TotalSpend': 'Całkowite wydatki'}
    )
    
    fig.update_layout(
        xaxis_title="Wykształcenie",
        yaxis_title="Całkowite wydatki",
        height=500
    )
    
    return fig

def plot_campaign_acceptance_rates(df: pd.DataFrame) -> go.Figure:
    """
    Tworzy wykres wskaźników akceptacji kampanii
    
    Args:
        df (pd.DataFrame): Dane z kolumnami kampanii
        
    Returns:
        go.Figure: Wykres wskaźników akceptacji kampanii
    """
    # Znajdź kolumny kampanii
    campaign_cols = [col for col in df.columns if col.startswith('AcceptedCmp')]
    
    if not campaign_cols:
        raise ValueError("❌ Nie znaleziono kolumn kampanii (AcceptedCmp*)")
    
    # Oblicz wskaźniki akceptacji
    acceptance_rates = df[campaign_cols].mean() * 100
    acceptance_rates = acceptance_rates.reset_index()
    acceptance_rates.columns = ['Kampania', 'Wskaźnik akceptacji (%)']
    
    # Mapowanie nazw
    campaign_names = {
        'AcceptedCmp1': 'Kampania 1',
        'AcceptedCmp2': 'Kampania 2',
        'AcceptedCmp3': 'Kampania 3',
        'AcceptedCmp4': 'Kampania 4',
        'AcceptedCmp5': 'Kampania 5'
    }
    
    acceptance_rates['Kampania'] = acceptance_rates['Kampania'].map(campaign_names)
    
    fig = px.bar(
        acceptance_rates,
        x='Kampania',
        y='Wskaźnik akceptacji (%)',
        title="Wskaźniki akceptacji kampanii marketingowych",
        color='Wskaźnik akceptacji (%)',
        color_continuous_scale='reds'
    )
    
    fig.update_layout(
        xaxis_title="Kampania",
        yaxis_title="Wskaźnik akceptacji (%)",
        height=400,
        showlegend=False
    )
    
    return fig

def create_eda_plots(df: pd.DataFrame, columns: List[str], plot_type: str = "histogram") -> go.Figure:
    """
    Tworzy wykresy do eksploracyjnej analizy danych (zachowana dla kompatybilności)
    
    Args:
        df (pd.DataFrame): Dane do wizualizacji
        columns (List[str]): Lista kolumn do wizualizacji
        plot_type (str): Typ wykresu ('histogram', 'box', 'scatter')
        
    Returns:
        go.Figure: Wykres Plotly
    """
    if plot_type == "histogram":
        fig = make_subplots(
            rows=(len(columns) + 1) // 2,
            cols=2,
            subplot_titles=columns
        )
        
        for i, col in enumerate(columns):
            row = i // 2 + 1
            col_idx = i % 2 + 1
            
            fig.add_trace(
                go.Histogram(x=df[col], name=col, showlegend=False),
                row=row, col=col_idx
            )
        
        fig.update_layout(
            height=300 * ((len(columns) + 1) // 2),
            title_text="Histogramy zmiennych numerycznych"
        )
        
    elif plot_type == "box":
        fig = go.Figure()
        
        for col in columns:
            fig.add_trace(go.Box(y=df[col], name=col))
        
        fig.update_layout(
            title="Box ploty zmiennych numerycznych",
            yaxis_title="Wartość"
        )
        
    elif plot_type == "scatter":
        if len(columns) >= 2:
            fig = px.scatter(
                df, x=columns[0], y=columns[1],
                title=f"Scatter plot: {columns[0]} vs {columns[1]}"
            )
        else:
            fig = go.Figure()
            fig.add_annotation(text="Potrzebne są co najmniej 2 kolumny do scatter plot")
    
    return fig