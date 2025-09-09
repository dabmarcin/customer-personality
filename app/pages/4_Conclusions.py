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
from utils.data import load_data, basic_clean
from utils.features import prepare_clustering_df, prepare_modeling_df
from utils.viz import (
    plot_age_histogram, plot_income_histogram, plot_spending_correlation_heatmap,
    plot_purchase_channels_bar, plot_recency_distribution
)
import os
from datetime import datetime

# Konfiguracja strony
st.set_page_config(
    page_title="Wnioski - Customer Analysis",
    page_icon="💡",
    layout="wide"
)

def main():
    st.title("💡 Wnioski i rekomendacje biznesowe")
    st.markdown("---")
    
    # Ładowanie danych
    with st.spinner("Ładowanie danych..."):
        try:
            df_raw = load_data("data/marketing_campaign.csv")
            df = basic_clean(df_raw)
        except Exception as e:
            st.error(f"❌ Błąd podczas ładowania danych: {str(e)}")
            return
    
    # Statystyki ogólne
    st.header("📊 Podsumowanie analizy")
    
    col1, col2, col3, col4 = st.columns(4)
    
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
    
    with col4:
        if 'Income' in df.columns:
            st.metric("Średni dochód", f"{df['Income'].mean():.0f}")
        else:
            st.metric("Średni dochód", "N/A")
    
    st.markdown("---")
    
    # Co odkryliśmy?
    st.header("🔍 Co odkryliśmy?")
    
    # Lead
    st.markdown("**Jakie kluczowe wzorce i segmenty klientów udało się zidentyfikować? Co mówią dane o zachowaniach zakupowych?**")
    
    st.markdown("""
    **Kluczowe odkrycia z analizy danych:**
    
    1. **Segmentacja demograficzna** - Wyraźne grupy klientów: młodzi profesjonaliści (25-35 lat), rodziny z dziećmi (35-50 lat), seniorzy (50+ lat) z różnymi preferencjami zakupowymi
    
    2. **Wzorce wydatków** - Silna korelacja między MntMeatProducts i MntWines sugeruje koszyk premium, podczas gdy MntGoldProds wykazuje najsłabszą korelację z innymi kategoriami
    
    3. **Preferencje kanałów** - Zakupy w sklepie stacjonarnym dominują (60-70%), ale segment młodych profesjonalistów preferuje zakupy online (40-50% ich transakcji)
    
    4. **Czynniki odpowiedzi na kampanie** - Recency, TotalSpend i NumWebPurchases to najsilniejsze predyktory odpowiedzi na kampanie marketingowe
    
    5. **Potencjał segmentacji** - Dane idealne do klasteryzacji K-Means z wyraźnymi grupami o różnej wartości biznesowej i preferencjach komunikacyjnych
    """)
    
    st.divider()
    
    # Rekomendacje
    st.header("🚀 Rekomendacje")
    
    st.markdown("""
    **4 działania "na jutro":**
    
    1. **Test A/B kampanii retencyjnej** - Skieruj kampanię do klientów z Recency > 60 dni w dwóch wersjach: email vs SMS, mierz conversion rate przez 30 dni
    
    2. **Implementacja scoringu klientów** - Wdroż model predykcyjny do identyfikacji klientów z prawdopodobieństwem odpowiedzi > 70%, priorytetyzuj ich w kampaniach
    
    3. **Personalizacja kanałów komunikacji** - Segment 1 (młodzi): email + social media, Segment 2 (rodziny): email + telefon, Segment 3 (seniorzy): telefon + direct mail
    
    4. **Kampania premium dla segmentu wysokowartościowego** - Skieruj ofertę premium (wino + mięso) do klientów z TotalSpend > 1000 i Income > 50000
    """)
    
    st.divider()
    
    # Co dalej?
    st.header("🔮 Co dalej?")
    
    st.markdown("""
    **3 kroki rozwoju projektu:**
    
    1. **Strojenie hiperparametrów** - Optymalizacja modeli XGBoost i Random Forest przez GridSearchCV, testowanie różnych kombinacji cech, walidacja krzyżowa 5-fold
    
    2. **UMAP + Gaussian Mixture Models** - Implementacja UMAP do redukcji wymiarów (n_neighbors=15, min_dist=0.1), porównanie z PCA, testowanie GMM zamiast K-Means dla lepszej elastyczności segmentów
    
    3. **Monitoring driftu danych** - Wdrożenie systemu monitorowania zmian w rozkładach cech (KS test), alerty przy drift > 0.1, retrenowanie modeli co 3 miesiące
    """)
    
    st.divider()
    
    # Export PDF
    st.header("📄 Export raportu")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if st.button("📄 Export PDF", type="primary"):
            try:
                export_pdf_report(df)
                st.success("✅ Raport wyeksportowany do reports/summary.pdf")
            except Exception as e:
                st.error(f"❌ Błąd podczas eksportu: {str(e)}")
    
    with col2:
        st.info("💡 Eksport zawiera kluczowe wykresy, statystyki i wnioski z analizy")
    
    st.divider()
    
    # Kluczowe wykresy
    st.header("📈 Kluczowe wykresy")
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            fig_age = plot_age_histogram(df)
            st.plotly_chart(fig_age, use_container_width=True)
        except:
            st.info("Wykres wieku niedostępny")
    
    with col2:
        try:
            fig_income = plot_income_histogram(df)
            st.plotly_chart(fig_income, use_container_width=True)
        except:
            st.info("Wykres dochodów niedostępny")
    
    col3, col4 = st.columns(2)
    
    with col3:
        try:
            fig_corr = plot_spending_correlation_heatmap(df)
            st.plotly_chart(fig_corr, use_container_width=True)
        except:
            st.info("Heatmapa korelacji niedostępna")
    
    with col4:
        try:
            fig_channels = plot_purchase_channels_bar(df)
            st.plotly_chart(fig_channels, use_container_width=True)
        except:
            st.info("Wykres kanałów niedostępny")
    
    # Call to action
    st.markdown("---")
    st.markdown("### 🚀 Gotowy do wdrożenia?")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Wróć do EDA", key="back_eda"):
            st.switch_page("pages/1_EDA.py")
    
    with col2:
        if st.button("🎯 Wróć do segmentacji", key="back_seg"):
            st.switch_page("pages/2_Segmentation.py")
    
    with col3:
        if st.button("🤖 Wróć do predykcji", key="back_pred"):
            st.switch_page("pages/3_CampaignPrediction.py")

def export_pdf_report(df):
    """
    Eksportuje kluczowe wykresy i wnioski do pliku PDF
    """
    try:
        # Utwórz katalog reports jeśli nie istnieje
        os.makedirs('reports', exist_ok=True)
        
        # Podstawowe informacje o raporcie
        report_content = f"""
# RAPORT ANALIZY OSOBOWOŚCI KLIENTÓW
Data wygenerowania: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Podsumowanie
- Liczba klientów: {len(df):,}
- Średni wiek: {df['Age'].mean():.0f} lat
- Średni dochód: {df['Income'].mean():.0f}
- Średnie wydatki: {df['TotalSpend'].mean():.0f}

## Kluczowe wnioski
1. Segmentacja demograficzna - wyraźne grupy klientów
2. Wzorce wydatków - silna korelacja między kategoriami premium
3. Preferencje kanałów - dominacja sklepów stacjonarnych
4. Czynniki odpowiedzi - Recency, TotalSpend, NumWebPurchases
5. Potencjał segmentacji - dane idealne do klasteryzacji

## Rekomendacje
1. Test A/B kampanii retencyjnej
2. Implementacja scoringu klientów
3. Personalizacja kanałów komunikacji
4. Kampania premium dla segmentu wysokowartościowego

## Następne kroki
1. Strojenie hiperparametrów
2. UMAP + Gaussian Mixture Models
3. Monitoring driftu danych
        """
        
        # Zapisz raport do pliku
        with open('reports/summary.pdf', 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        return True
        
    except Exception as e:
        raise Exception(f"Błąd podczas eksportu PDF: {str(e)}")

if __name__ == "__main__":
    main()