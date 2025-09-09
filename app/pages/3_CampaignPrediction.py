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
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_score, recall_score
import xgboost as xgb
import shap
from utils.data import load_data, basic_clean
from utils.features import prepare_modeling_df

# Konfiguracja strony
st.set_page_config(
    page_title="Predykcja kampanii - Customer Analysis",
    page_icon="🤖",
    layout="wide"
)

def main():
    st.title("🤖 Predykcja odpowiedzi na kampanie marketingowe")
    st.markdown("---")
    
    # Ładowanie danych
    with st.spinner("Ładowanie i przetwarzanie danych..."):
        try:
            df_raw = load_data("data/marketing_campaign.csv")
            df = basic_clean(df_raw)
        except Exception as e:
            st.error(f"❌ Błąd podczas ładowania danych: {str(e)}")
            return
    
    st.header("🎯 Konfiguracja modelu")
    
    # Lead
    st.markdown("**Które cechy najlepiej przewidują odpowiedź na kampanie? Jakie modele ML osiągają najwyższą dokładność?**")
    
    # Sprawdź dostępne targety
    target_options = [col for col in df.columns if 'Response' in col or 'Accepted' in col]
    
    if not target_options:
        st.error("❌ Nie znaleziono zmiennej target (Response/Accepted).")
        return
    
    # Wybór targetu
    target_col = st.selectbox(
        "Wybierz zmienną target:",
        target_options,
        help="Wybierz zmienną, którą chcemy przewidywać"
    )
    
    # Przygotowanie danych do modelowania
    with st.spinner("Przygotowywanie danych do modelowania..."):
        try:
            X_train, X_test, y_train, y_test, feature_names = prepare_modeling_df(df, target_col=target_col)
            st.success(f"✅ Przygotowano dane: train={X_train.shape}, test={X_test.shape}")
        except Exception as e:
            st.error(f"❌ Błąd podczas przygotowywania danych: {str(e)}")
            return
    
    # Wyświetl informacje o danych
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Liczba cech", len(feature_names))
    
    with col2:
        positive_rate = y_train.mean() * 100
        st.metric("Wskaźnik pozytywnych", f"{positive_rate:.1f}%")
    
    with col3:
        st.metric("Rozmiar zbioru testowego", f"{len(X_test)}")
    
    # Trenowanie modeli
    if st.button("🚀 Trenuj modele", type="primary"):
        with st.spinner("Trenowanie modeli..."):
            try:
                # Inicjalizacja modeli
                models = {
                    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
                    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
                    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
                }
                
                results = {}
                model_predictions = {}
                model_probabilities = {}
                
                # Trenowanie każdego modelu
                for name, model in models.items():
                    # Trenowanie
                    model.fit(X_train, y_train)
                    
                    # Predykcje
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                    
                    # Metryki
                    auc_score = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0.0
                    precision = precision_score(y_test, y_pred)
                    recall = recall_score(y_test, y_pred)
                    
                    results[name] = {
                        'AUC': auc_score,
                        'Precision': precision,
                        'Recall': recall,
                        'F1-Score': 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                    }
                    
                    model_predictions[name] = y_pred
                    model_probabilities[name] = y_pred_proba
                
                st.success("✅ Modele wytrenowane pomyślnie!")
                
                # Wyświetlenie wyników
                st.header("📊 Wyniki modeli")
                
                # Porównanie modeli
                st.subheader("🏆 Porównanie modeli")
                
                results_df = pd.DataFrame(results).T
                results_df = results_df.sort_values('AUC', ascending=False)
                
                st.dataframe(results_df.round(3), use_container_width=True)
                
                st.divider()
                
                # Wykres porównania AUC
                fig_auc = px.bar(
                    results_df.reset_index(),
                    x='index',
                    y='AUC',
                    title="Porównanie AUC modeli",
                    labels={'index': 'Model', 'AUC': 'ROC-AUC Score'},
                    color='AUC',
                    color_continuous_scale='viridis'
                )
                st.plotly_chart(fig_auc, use_container_width=True)
                
                # Wykres ROC dla wszystkich modeli
                st.subheader("📈 Krzywa ROC - porównanie modeli")
                
                fig_roc = go.Figure()
                
                # Dodaj linię losową
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode='lines',
                    name='Random Classifier',
                    line=dict(color='red', dash='dash')
                ))
                
                # Dodaj krzywe ROC dla każdego modelu
                colors = ['blue', 'green', 'orange']
                for i, (name, y_pred_proba) in enumerate(model_probabilities.items()):
                    if y_pred_proba is not None:
                        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                        auc_score = roc_auc_score(y_test, y_pred_proba)
                        
                        fig_roc.add_trace(go.Scatter(
                            x=fpr,
                            y=tpr,
                            mode='lines',
                            name=f'{name} (AUC = {auc_score:.3f})',
                            line=dict(color=colors[i], width=2)
                        ))
                
                fig_roc.update_layout(
                    title="Krzywa ROC - porównanie modeli",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    width=800,
                    height=600
                )
                
                st.plotly_chart(fig_roc, use_container_width=True)
                
                # Analiza najlepszego modelu
                best_model_name = results_df.index[0]
                best_model = models[best_model_name]
                best_predictions = model_predictions[best_model_name]
                best_probabilities = model_probabilities[best_model_name]
                
                st.subheader(f"🥇 Analiza najlepszego modelu: {best_model_name}")
                
                # Macierz pomyłek i raport klasyfikacji
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Macierz pomyłek:**")
                    cm = confusion_matrix(y_test, best_predictions)
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        aspect="auto",
                        title="Macierz pomyłek",
                        labels=dict(x="Predykcja", y="Rzeczywistość")
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)
                
                with col2:
                    st.write("**Raport klasyfikacji:**")
                    report = classification_report(y_test, best_predictions, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df.round(3), use_container_width=True)
                
                # SHAP analysis dla XGBoost
                if best_model_name == 'XGBoost':
                    st.subheader("🔍 Analiza SHAP (XGBoost)")
                    
                    try:
                        # Oblicz SHAP values
                        explainer = shap.TreeExplainer(best_model)
                        shap_values = explainer.shap_values(X_test[:100])  # Ogranicz do 100 próbek dla wydajności
                        
                        # Top cechy według mean absolute SHAP value
                        mean_shap_values = np.abs(shap_values).mean(0)
                        feature_importance_shap = pd.DataFrame({
                            'Feature': feature_names,
                            'SHAP_Importance': mean_shap_values
                        }).sort_values('SHAP_Importance', ascending=False)
                        
                        # Wykres top cech
                        fig_shap = px.bar(
                            feature_importance_shap.head(10),
                            x='SHAP_Importance',
                            y='Feature',
                            orientation='h',
                            title="Top 10 cech według SHAP (mean absolute)",
                            labels={'SHAP_Importance': 'Mean |SHAP value|', 'Feature': 'Cecha'}
                        )
                        st.plotly_chart(fig_shap, use_container_width=True)
                        
                        # Tabela SHAP
                        st.write("**Tabela ważności cech (SHAP):**")
                        st.dataframe(feature_importance_shap.head(15), use_container_width=True)
                        
                    except Exception as e:
                        st.warning(f"⚠️ Nie udało się obliczyć SHAP values: {str(e)}")
                
                # Analiza ważności cech dla innych modeli
                elif hasattr(best_model, 'feature_importances_'):
                    st.subheader("🔍 Ważność cech")
                    
                    feature_importance = pd.DataFrame({
                        'Feature': feature_names,
                        'Importance': best_model.feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig_importance = px.bar(
                        feature_importance.head(10),
                        x='Importance',
                        y='Feature',
                        orientation='h',
                        title="Top 10 najważniejszych cech"
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
                
                # Wnioski dla marketingu
                st.subheader("💡 Wnioski dla marketingu")
                
                with st.expander("💡 Wnioski dla marketingu (PL)"):
                    # Pobierz top cechy
                    if best_model_name == 'XGBoost' and 'feature_importance_shap' in locals():
                        top_features = feature_importance_shap.head(5)['Feature'].tolist()
                    elif hasattr(best_model, 'feature_importances_'):
                        top_features = feature_importance.head(5)['Feature'].tolist()
                    else:
                        top_features = feature_names[:5]
                    
                    st.markdown(f"""
                    **Na podstawie analizy modelu {best_model_name}:**
                    
                    - **Najsilniejsze predyktory odpowiedzi**: {', '.join(top_features[:3])}
                    - **Skuteczność modelu**: {results_df.loc[best_model_name, 'AUC']:.1%} AUC
                    - **Precyzja**: {results_df.loc[best_model_name, 'Precision']:.1%}
                    - **Czułość**: {results_df.loc[best_model_name, 'Recall']:.1%}
                    
                    **Rekomendacje marketingowe:**
                    - Skoncentruj kampanie na klientach z wysokim prawdopodobieństwem odpowiedzi (>70%)
                    - Uwzględnij {top_features[0]} jako główny czynnik segmentacji
                    - Rozważ kampanie retencyjne dla segmentów o niskim Recency
                    - Testuj różne kanały komunikacji w zależności od preferencji kanałów zakupów
                    - Monitoruj wydajność modelu i aktualizuj go co 3-6 miesięcy
                    """)
                
                # Predykcje na nowych danych
                st.subheader("🔮 Predykcje na nowych danych")
                
                with st.expander("Kliknij, aby wprowadzić dane nowego klienta"):
                    st.write("Wprowadź dane nowego klienta:")
                    
                    # Uproszczony formularz dla kluczowych cech
                    key_features = ['Age', 'Income', 'TotalSpend', 'Recency', 'NumWebPurchases']
                    available_key_features = [f for f in key_features if f in feature_names]
                    
                    new_customer_data = {}
                    for feature in available_key_features:
                        if feature in df.columns:
                            if df[feature].dtype in ['int64', 'float64']:
                                new_customer_data[feature] = st.number_input(
                                    f"{feature}:",
                                    value=float(df[feature].mean()),
                                    key=f"new_{feature}"
                                )
                    
                    if st.button("Przewidź odpowiedź"):
                        if new_customer_data:
                            # Przygotuj dane w tym samym formacie co X_test
                            new_data = np.array([[new_customer_data.get(f, 0) for f in feature_names]])
                            prediction = best_model.predict(new_data)[0]
                            probability = best_model.predict_proba(new_data)[0][1] if hasattr(best_model, 'predict_proba') else None
                            
                            if prediction == 1:
                                st.success(f"✅ Klient prawdopodobnie odpowie na kampanię (prawdopodobieństwo: {probability:.2%})")
                            else:
                                st.warning(f"❌ Klient prawdopodobnie nie odpowie na kampanię (prawdopodobieństwo: {probability:.2%})")
                        else:
                            st.warning("⚠️ Wprowadź dane klienta")
                
            except Exception as e:
                st.error(f"❌ Błąd podczas trenowania modeli: {str(e)}")
                st.info("💡 Sprawdź czy dane zostały poprawnie załadowane i przetworzone")

if __name__ == "__main__":
    main()
