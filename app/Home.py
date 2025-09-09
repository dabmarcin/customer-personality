# Ensure project root (…/customer-personality) is on sys.path
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]  # parent of /app = project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.data import load_data, basic_clean

# Konfiguracja strony
st.set_page_config(
    page_title="Customer Personality — Portfolio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styl CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 3rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-size: 1rem;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #155a8a;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Nagłówek główny
    st.markdown('<h1 class="main-header">📈 Customer Personality — Portfolio</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="sub-header">Analiza segmentacji klientów i predykcja odpowiedzi na kampanie marketingowe</h2>', unsafe_allow_html=True)
    
    # Opis projektu - pitch
    st.markdown("""
    ## 🎯 O projekcie
    
    **Celem projektu jest segmentacja klientów i predykcja odpowiedzi na kampanie marketingowe na bazie datasetu Customer Personality.** 
    
    Krótko, konkretnie i biznesowo — tak, aby rekruter szybko zobaczył wartość. Projekt demonstruje pełny pipeline analizy danych: od EDA, przez feature engineering, segmentację K-Means, po modele predykcyjne XGBoost i wizualizacje interaktywne.
    """)
    
    st.divider()
    
    # Ładowanie i wyświetlanie danych
    st.markdown("## 📊 Podgląd danych")
    
    with st.spinner("Ładowanie danych..."):
        try:
            # Wczytaj dane
            df_raw = load_data("data/marketing_campaign.csv")
            df = basic_clean(df_raw)
            
            # Metadane
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Liczba rekordów", f"{len(df):,}")
            
            with col2:
                if 'Dt_Customer' in df.columns:
                    date_range = f"{df['Dt_Customer'].min().strftime('%Y-%m-%d')} - {df['Dt_Customer'].max().strftime('%Y-%m-%d')}"
                    st.metric("Zakres dat", date_range)
                else:
                    st.metric("Zakres dat", "N/A")
            
            with col3:
                missing_count = df.isnull().sum().sum()
                st.metric("Brakujące wartości", f"{missing_count:,}")
            
            with col4:
                st.metric("Liczba cech", f"{len(df.columns):,}")
            
            # Podgląd danych
            st.markdown("### 🔍 Pierwsze 5 wierszy danych")
            st.dataframe(df.head(), use_container_width=True)
            
            st.divider()
            
            # Informacje o danych
            with st.expander("📋 Szczegółowe informacje o danych"):
                st.markdown("**Typy danych:**")
                st.dataframe(df.dtypes.to_frame("Typ danych"))
                
                st.markdown("**Statystyki opisowe:**")
                st.dataframe(df.describe())
                
                if missing_count > 0:
                    st.markdown("**Brakujące wartości:**")
                    missing_data = df.isnull().sum()
                    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
                    st.dataframe(missing_data.to_frame("Liczba braków"))
                else:
                    st.success("✅ Brak brakujących wartości w danych!")
            
        except FileNotFoundError as e:
            st.error(f"❌ {str(e)}")
            st.info("💡 Sprawdź czy plik data/marketing_campaign.csv istnieje w katalogu projektu")
            st.stop()
        except ValueError as e:
            st.error(f"❌ {str(e)}")
            st.info("💡 Sprawdź czy plik CSV zawiera wszystkie wymagane kolumny")
            st.stop()
        except Exception as e:
            st.error(f"❌ Nieoczekiwany błąd podczas ładowania danych: {str(e)}")
            st.info("💡 Sprawdź logi aplikacji lub skontaktuj się z administratorem")
            st.stop()
    
    # Nawigacja główna
    st.divider()
    st.markdown("## 🚀 Rozpocznij analizę")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Eksploracyjna analiza danych", key="eda_btn", use_container_width=True):
            st.switch_page("pages/1_EDA.py")
    
    with col2:
        if st.button("🎯 Segmentacja klientów", key="seg_btn", use_container_width=True):
            st.switch_page("pages/2_Segmentation.py")
    
    col3, col4 = st.columns(2)
    
    with col3:
        if st.button("🤖 Predykcja kampanii", key="pred_btn", use_container_width=True):
            st.switch_page("pages/3_CampaignPrediction.py")
    
    with col4:
        if st.button("💡 Wnioski i rekomendacje", key="concl_btn", use_container_width=True):
            st.switch_page("pages/4_Conclusions.py")
    
    # Sidebar z menu i linkami
    with st.sidebar:
        st.markdown("## 🚀 Menu")
        
        # Nawigacja
        if st.button("📊 EDA", use_container_width=True):
            st.switch_page("pages/1_EDA.py")
        
        if st.button("🎯 Segmentacja", use_container_width=True):
            st.switch_page("pages/2_Segmentation.py")
        
        if st.button("🤖 Predykcja", use_container_width=True):
            st.switch_page("pages/3_CampaignPrediction.py")
        
        if st.button("💡 Wnioski", use_container_width=True):
            st.switch_page("pages/4_Conclusions.py")
        
        st.markdown("---")
        
        # Linki
        st.markdown("## 🔗 Linki")
        st.markdown("""
        **GitHub:** [Repository](https://github.com/username/customer-personality-analysis)
        
        **LinkedIn:** [Profil](https://linkedin.com/in/username)
        
        **Portfolio:** [Strona główna](https://portfolio.com)
        """)
        
        st.markdown("---")
        
        # Technologie
        st.markdown("## 🛠️ Stack technologiczny")
        st.markdown("""
        - **Python 3.11**
        - **Streamlit** - UI
        - **Plotly** - wizualizacje
        - **Scikit-learn** - ML
        - **XGBoost** - modele
        - **Pandas** - analiza danych
        """)

if __name__ == "__main__":
    main()
