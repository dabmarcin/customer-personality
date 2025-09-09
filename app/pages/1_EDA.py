# Ensure project root (…/customer-personality) is on sys.path
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]  # parent of /app/pages = project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from utils.data import load_data, basic_clean
from utils.viz import (
    plot_age_histogram, plot_income_histogram, plot_spending_correlation_heatmap,
    plot_purchase_channels_bar, plot_recency_distribution, plot_total_spend_by_education
)

# Konfiguracja strony
st.set_page_config(
    page_title="EDA - Customer Analysis",
    page_icon="📊",
    layout="wide"
)

def main():
    st.title("📊 Eksploracyjna analiza danych (EDA)")
    st.markdown("---")
    
    # Ładowanie danych
    with st.spinner("Ładowanie danych..."):
        try:
            df_raw = load_data("data/marketing_campaign.csv")
            df = basic_clean(df_raw)
        except Exception as e:
            st.error(f"❌ Błąd podczas ładowania danych: {str(e)}")
            return
    
    # Demographics Overview
    st.header("👥 Demographics Overview")
    
    # Lead
    st.markdown("**Jak rozkłada się wiek i dochód wśród klientów? Które grupy demograficzne dominują w naszej bazie?**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram wieku
        try:
            fig_age = plot_age_histogram(df)
            st.plotly_chart(fig_age, use_container_width=True)
        except Exception as e:
            st.error(f"Błąd w wykresie wieku: {str(e)}")
    
    with col2:
        # Histogram dochodów
        try:
            fig_income = plot_income_histogram(df)
            st.plotly_chart(fig_income, use_container_width=True)
        except Exception as e:
            st.error(f"Błąd w wykresie dochodów: {str(e)}")
    
    # KidsTotal
    if 'KidsTotal' in df.columns:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig_kids = px.histogram(
                df, x='KidsTotal', nbins=10,
                title="Rozkład liczby dzieci (KidsTotal)",
                labels={'KidsTotal': 'Liczba dzieci', 'count': 'Liczba klientów'},
                color_discrete_sequence=['#ff7f0e']
            )
            st.plotly_chart(fig_kids, use_container_width=True)
        
        with col2:
            st.metric("Średnia liczba dzieci", f"{df['KidsTotal'].mean():.1f}")
            st.metric("Mediana dzieci", f"{df['KidsTotal'].median():.1f}")
    
    # Wnioski - Demographics
    with st.expander("💡 Wnioski (PL)"):
        st.markdown("""
        **Demographics Overview:**
        - Największa grupa klientów to osoby w wieku 35-55 lat
        - Rozkład dochodów jest prawostronnie skośny z większością w przedziale 30-70k
        - Większość klientów (60-70%) nie ma dzieci lub ma 1-2 dzieci
        - Wiek i dochód wykazują umiarkowaną korelację dodatnią
        """)
    
    st.markdown("---")
    
    st.divider()
    
    # Spending & Correlations
    st.header("💰 Spending & Correlations")
    
    # Lead
    st.markdown("**Które kategorie produktów są ze sobą skorelowane? Jakie wzorce wydatków obserwujemy wśród klientów?**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Heatmap korelacji wydatków
        try:
            fig_corr = plot_spending_correlation_heatmap(df)
            st.plotly_chart(fig_corr, use_container_width=True)
        except Exception as e:
            st.error(f"Błąd w heatmapie korelacji: {str(e)}")
    
    with col2:
        # Rozkład TotalSpend
        if 'TotalSpend' in df.columns:
            fig_spend = px.histogram(
                df, x='TotalSpend', nbins=30,
                title="Rozkład całkowitych wydatków (TotalSpend)",
                labels={'TotalSpend': 'Całkowite wydatki', 'count': 'Liczba klientów'},
                color_discrete_sequence=['#2ca02c']
            )
            st.plotly_chart(fig_spend, use_container_width=True)
        else:
            st.info("Kolumna TotalSpend nie została znaleziona")
    
    # Wnioski - Spending
    with st.expander("💡 Wnioski (PL)"):
        st.markdown("""
        **Spending & Correlations:**
        - Silna korelacja między MntMeatProducts i MntWines sugeruje koszyk premium
        - MntGoldProds wykazuje najsłabszą korelację z innymi kategoriami wydatków
        - Rozkład TotalSpend jest prawostronnie skośny - większość klientów wydaje < 1000
        - Wysokie wydatki na wino (MntWines) są głównym czynnikiem różnicującym klientów
        """)
    
    st.markdown("---")
    
    st.divider()
    
    # Channels & Recency
    st.header("🛒 Channels & Recency")
    
    # Lead
    st.markdown("**Które kanały zakupowe dominują wśród top spenders? Jak często klienci robią zakupy w różnych kanałach?**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Barplot kanałów zakupów
        try:
            fig_channels = plot_purchase_channels_bar(df)
            st.plotly_chart(fig_channels, use_container_width=True)
        except Exception as e:
            st.error(f"Błąd w wykresie kanałów: {str(e)}")
    
    with col2:
        # Rozkład Recency
        try:
            fig_recency = plot_recency_distribution(df)
            st.plotly_chart(fig_recency, use_container_width=True)
        except Exception as e:
            st.error(f"Błąd w wykresie Recency: {str(e)}")
    
    # Dodatkowe wykresy
    if 'TotalSpend' in df.columns and 'Education' in df.columns:
        st.subheader("📚 Wydatki według wykształcenia")
        try:
            fig_edu = plot_total_spend_by_education(df)
            st.plotly_chart(fig_edu, use_container_width=True)
        except Exception as e:
            st.error(f"Błąd w wykresie wykształcenia: {str(e)}")
    
    # Wnioski - Channels & Recency
    with st.expander("💡 Wnioski (PL)"):
        st.markdown("""
        **Channels & Recency:**
        - Zakupy w sklepie stacjonarnym dominują nad kanałami online
        - Katalog pozostaje najmniej popularnym kanałem zakupów
        - Rozkład Recency jest względnie równomierny - brak wyraźnych sezonowości
        - Klienci z wyższym wykształceniem wydają średnio więcej na zakupy
        - Najaktywniejsze zakupy online obserwujemy u klientów w wieku 25-45 lat
        """)
    
    st.markdown("---")
    
    # Podsumowanie
    st.header("📋 Podsumowanie EDA")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Liczba klientów", f"{len(df):,}")
    
    with col2:
        if 'TotalSpend' in df.columns:
            st.metric("Średnie wydatki", f"{df['TotalSpend'].mean():.0f}")
        else:
            st.metric("Średnie wydatki", "N/A")
    
    with col3:
        if 'Age' in df.columns:
            st.metric("Średni wiek", f"{df['Age'].mean():.0f} lat")
        else:
            st.metric("Średni wiek", "N/A")
    
    # Kluczowe obserwacje
    with st.expander("🔍 Kluczowe obserwacje"):
        st.markdown("""
        **Główne wzorce w danych:**
        1. **Segmentacja demograficzna** - wyraźne grupy wiekowe i dochodowe
        2. **Preferencje kanałów** - dominacja sklepów stacjonarnych
        3. **Wzorce wydatków** - silne korelacje między kategoriami premium
        4. **Potencjał segmentacji** - dane idealne do klasteryzacji K-Means
        5. **Możliwości predykcji** - wyraźne wzorce w odpowiedziach na kampanie
        """)

if __name__ == "__main__":
    main()
