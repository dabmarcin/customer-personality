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
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from utils.data import load_data, basic_clean
from utils.features import prepare_clustering_df

# Konfiguracja strony
st.set_page_config(
    page_title="Segmentacja - Customer Analysis",
    page_icon="🎯",
    layout="wide"
)

def main():
    st.title("🎯 Segmentacja klientów")
    st.markdown("---")
    
    # Ładowanie danych
    with st.spinner("Ładowanie i przetwarzanie danych..."):
        try:
            df_raw = load_data("data/marketing_campaign.csv")
            df = basic_clean(df_raw)
        except Exception as e:
            st.error(f"❌ Błąd podczas ładowania danych: {str(e)}")
            return
    
    st.header("🔧 Konfiguracja segmentacji")
    
    # Lead
    st.markdown("**Ile różnych segmentów klientów możemy wyróżnić? Które cechy najlepiej różnicują naszych klientów?**")
    
    # Kontrolka k (2-8)
    k = st.slider(
        "Liczba klastrów (k):",
        min_value=2,
        max_value=8,
        value=4,
        help="Wybierz optymalną liczbę segmentów klientów"
    )
    
    # Przygotowanie danych do klasteryzacji
    with st.spinner("Przygotowywanie danych do segmentacji..."):
        try:
            X_scaled, meta_cols = prepare_clustering_df(df)
            st.success(f"✅ Przygotowano {X_scaled.shape[0]} klientów z {X_scaled.shape[1]} cechami")
        except Exception as e:
            st.error(f"❌ Błąd podczas przygotowywania danych: {str(e)}")
            return
    
    # Wykonanie segmentacji
    if st.button("🚀 Wykonaj segmentację", type="primary"):
        with st.spinner("Wykonywanie segmentacji K-Means..."):
            try:
                # Trenowanie KMeans
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                clusters = kmeans.fit_predict(X_scaled)
                
                # Obliczenie silhouette score
                silhouette_avg = silhouette_score(X_scaled, clusters)
                
                # Dodanie klastrów do danych
                df['Cluster'] = clusters
                
                st.success(f"✅ Segmentacja zakończona! Silhouette Score: {silhouette_avg:.3f}")
                
                # Wyświetlenie wyników
                st.header("📊 Wyniki segmentacji")
                
                # Statystyki klastrów
                st.subheader("📈 Charakterystyka klastrów")
                
                # Wybierz kluczowe cechy do analizy
                key_features = ['Age', 'Income', 'TotalSpend', 'NumWebPurchases', 
                              'NumCatalogPurchases', 'NumStorePurchases', 'Recency', 
                              'AcceptedCampaignsTotal']
                
                available_features = [col for col in key_features if col in df.columns]
                
                if available_features:
                    cluster_stats = df.groupby('Cluster')[available_features].mean()
                    
                    # Formatowanie tabeli
                    cluster_stats_display = cluster_stats.round(2)
                    cluster_stats_display['Liczba_klientów'] = df['Cluster'].value_counts().sort_index()
                    cluster_stats_display['Procent'] = (df['Cluster'].value_counts(normalize=True).sort_index() * 100).round(1)
                    
                    st.dataframe(cluster_stats_display, use_container_width=True)
                else:
                    st.warning("⚠️ Nie znaleziono kluczowych cech do analizy")
                
                st.divider()
                
                # Wizualizacja klastrów - PCA 2D
                st.subheader("🎨 Wizualizacja segmentacji (PCA 2D)")
                
                # PCA dla wizualizacji 2D
                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(X_scaled)
                
                # Wykres 2D
                fig_2d = px.scatter(
                    x=X_pca[:, 0],
                    y=X_pca[:, 1],
                    color=clusters,
                    title=f"Segmentacja klientów (K-Means, k={k})",
                    labels={'x': f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
                           'y': f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)',
                           'color': 'Segment'},
                    color_discrete_sequence=px.colors.qualitative.Set1
                )
                
                fig_2d.update_layout(
                    width=800,
                    height=600
                )
                
                st.plotly_chart(fig_2d, use_container_width=True)
                
                # Profil segmentów
                st.subheader("👥 Profil segmentów")
                
                with st.expander("💡 Profil segmentów — skrót (PL)"):
                    st.markdown("**Charakterystyka segmentów:**")
                    
                    for cluster_id in range(k):
                        cluster_data = df[df['Cluster'] == cluster_id]
                        cluster_size = len(cluster_data)
                        cluster_pct = (cluster_size / len(df)) * 100
                        
                        # Oblicz charakterystyki segmentu
                        avg_age = cluster_data['Age'].mean() if 'Age' in cluster_data.columns else 0
                        avg_income = cluster_data['Income'].mean() if 'Income' in cluster_data.columns else 0
                        avg_spend = cluster_data['TotalSpend'].mean() if 'TotalSpend' in cluster_data.columns else 0
                        avg_web = cluster_data['NumWebPurchases'].mean() if 'NumWebPurchases' in cluster_data.columns else 0
                        avg_store = cluster_data['NumStorePurchases'].mean() if 'NumStorePurchases' in cluster_data.columns else 0
                        avg_recency = cluster_data['Recency'].mean() if 'Recency' in cluster_data.columns else 0
                        avg_campaigns = cluster_data['AcceptedCampaignsTotal'].mean() if 'AcceptedCampaignsTotal' in cluster_data.columns else 0
                        
                        st.markdown(f"""
                        **Segment {cluster_id}** ({cluster_size} klientów, {cluster_pct:.1f}%):
                        - Średni wiek: {avg_age:.0f} lat, dochód: {avg_income:.0f}
                        - Wydatki: {avg_spend:.0f}, Recency: {avg_recency:.0f} dni
                        - Kanały: online {avg_web:.1f}, sklep {avg_store:.1f}
                        - Kampanie: {avg_campaigns:.1f} zaakceptowanych
                        """)
                
                # Szczegółowa analiza klastrów
                st.subheader("🔍 Szczegółowa analiza segmentów")
                
                for cluster_id in range(k):
                    cluster_data = df[df['Cluster'] == cluster_id]
                    cluster_size = len(cluster_data)
                    cluster_pct = (cluster_size / len(df)) * 100
                    
                    with st.expander(f"Segment {cluster_id} ({cluster_size} klientów, {cluster_pct:.1f}%)"):
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Charakterystyka demograficzna:**")
                            if 'Age' in cluster_data.columns:
                                st.write(f"Średni wiek: {cluster_data['Age'].mean():.1f} lat")
                            if 'Income' in cluster_data.columns:
                                st.write(f"Średni dochód: {cluster_data['Income'].mean():.0f}")
                            if 'Education' in cluster_data.columns:
                                st.write("**Edukacja:**")
                                edu_counts = cluster_data['Education'].value_counts()
                                st.write(edu_counts)
                        
                        with col2:
                            st.write("**Zachowania zakupowe:**")
                            if 'TotalSpend' in cluster_data.columns:
                                st.write(f"Średnie wydatki: {cluster_data['TotalSpend'].mean():.0f}")
                            if 'NumWebPurchases' in cluster_data.columns:
                                st.write(f"Zakupy online: {cluster_data['NumWebPurchases'].mean():.1f}")
                            if 'NumStorePurchases' in cluster_data.columns:
                                st.write(f"Zakupy w sklepie: {cluster_data['NumStorePurchases'].mean():.1f}")
                            if 'Recency' in cluster_data.columns:
                                st.write(f"Recency: {cluster_data['Recency'].mean():.1f} dni")
                
                # Rekomendacje marketingowe
                st.subheader("💡 Rekomendacje marketingowe")
                
                with st.expander("Kliknij, aby zobaczyć rekomendacje"):
                    st.markdown("""
                    **Na podstawie segmentacji klientów:**
                    
                    - **Segment 0**: [Charakterystyka i rekomendacje na podstawie danych]
                    - **Segment 1**: [Charakterystyka i rekomendacje na podstawie danych]
                    - **Segment 2**: [Charakterystyka i rekomendacje na podstawie danych]
                    - **Segment 3**: [Charakterystyka i rekomendacje na podstawie danych]
                    
                    **Ogólne rekomendacje:**
                    - Personalizacja kampanii dla każdego segmentu
                    - Dostosowanie kanałów komunikacji
                    - Optymalizacja timing'u kampanii
                    - Tworzenie dedykowanych ofert
                    """)
                
                # Zapisanie wyników
                if st.button("💾 Zapisz wyniki segmentacji"):
                    try:
                        df.to_csv('data/segmented_customers.csv', index=False)
                        st.success("✅ Wyniki zapisane do pliku segmented_customers.csv")
                    except Exception as e:
                        st.error(f"❌ Błąd podczas zapisywania: {str(e)}")
                
            except Exception as e:
                st.error(f"❌ Błąd podczas segmentacji: {str(e)}")
                st.info("💡 Sprawdź czy dane zostały poprawnie załadowane i przetworzone")

if __name__ == "__main__":
    main()