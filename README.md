# 📈 Customer Personality Analysis

## 🎯 Cel projektu

Projekt **Customer Personality Analysis** to kompleksowa aplikacja do analizy segmentacji klientów i predykcji odpowiedzi na kampanie marketingowe. Aplikacja wykorzystuje zaawansowane techniki machine learning (K-Means, XGBoost, Random Forest) oraz interaktywne wizualizacje Plotly do identyfikacji wzorców zachowań klientów i optymalizacji strategii marketingowych.

## 🖼️ Zrzuty ekranu

### Strona główna - Przegląd danych
![Home Page](screenshots/home.png)
*Przegląd danych, kluczowe metryki i nawigacja do analiz*

### Eksploracyjna analiza danych (EDA)
![EDA Page](screenshots/eda.png)
*Analiza demografii, wzorców wydatków i preferencji kanałów zakupowych*

### Segmentacja klientów
![Segmentation Page](screenshots/segmentation.png)
*Klasteryzacja K-Means z wizualizacją PCA i charakterystyką segmentów*

### Predykcja kampanii
![Campaign Prediction Page](screenshots/prediction.png)
*Porównanie modeli ML, analiza SHAP i metryki wydajności*

### Wnioski i rekomendacje
![Conclusions Page](screenshots/conclusions.png)
*Kluczowe odkrycia, rekomendacje biznesowe i plan działania*

## 🚀 Instrukcja uruchomienia

### Wymagania
- Python 3.11
- Conda environment manager

### Kroki instalacji

1. **Sklonuj repozytorium:**
```bash
git clone <repository-url>
cd customer-personality
```

2. **Utwórz i aktywuj środowisko Conda:**
```bash
conda create -n customer_analysis python=3.11 -y
conda activate customer_analysis
```

3. **Zainstaluj zależności:**
```bash
pip install -r requirements.txt
```

4. **Uruchom aplikację:**
```bash
streamlit run app/Home.py
```

5. **Otwórz przeglądarkę:**
Aplikacja będzie dostępna pod adresem: `http://localhost:8501`

## 🔍 Co pokazuje projekt

### 1. **Eksploracyjna analiza danych (EDA)**
- Analiza demografii klientów (wiek, dochód, wykształcenie)
- Wzorce wydatków i korelacje między kategoriami produktów
- Preferencje kanałów zakupowych (online, katalog, sklep stacjonarny)
- Rozkład recency i częstotliwości zakupów

### 2. **Segmentacja klientów (K-Means)**
- Automatyczna identyfikacja segmentów klientów (2-8 klastrów)
- Wizualizacja segmentów w 2D (PCA)
- Charakterystyka każdego segmentu (średnie wartości cech)
- Ocena jakości segmentacji (Silhouette Score)

### 3. **Predykcja odpowiedzi na kampanie**
- Porównanie modeli ML: Logistic Regression, Random Forest, XGBoost
- Metryki wydajności: ROC-AUC, Precision, Recall, F1-Score
- Analiza SHAP dla interpretacji modeli
- Identyfikacja najważniejszych cech wpływających na odpowiedź

### 4. **Wizualizacje interaktywne**
- Histogramy i wykresy rozkładów (Plotly)
- Heatmapy korelacji
- Wykresy ROC i porównania modeli
- Interaktywne tabele i metryki

### 5. **Wnioski biznesowe i rekomendacje**
- Kluczowe odkrycia z analizy danych
- Konkretne rekomendacje marketingowe
- Plan działania i następne kroki
- Export raportu do PDF

## 🛠️ Stack technologiczny

- **Python 3.11** - Język programowania
- **Streamlit** - Framework aplikacji webowych
- **Plotly** - Interaktywne wizualizacje
- **Pandas & NumPy** - Przetwarzanie danych
- **Scikit-learn** - Machine learning
- **XGBoost** - Gradient boosting
- **SHAP** - Interpretacja modeli

## 📊 Struktura projektu

```
customer-personality/
├── app/
│   ├── Home.py                 # Strona główna
│   └── pages/
│       ├── 1_EDA.py           # Eksploracyjna analiza danych
│       ├── 2_Segmentation.py  # Segmentacja klientów
│       ├── 3_CampaignPrediction.py  # Predykcja kampanii
│       └── 4_Conclusions.py   # Wnioski i rekomendacje
├── data/
│   └── marketing_campaign.csv  # Dataset
├── utils/
│   ├── data.py                # Funkcje ładowania danych
│   ├── features.py            # Inżynieria cech
│   ├── viz.py                 # Wizualizacje
│   └── ml.py                  # Modele ML
├── models/                    # Zapisane modele
├── reports/                   # Raporty PDF
└── requirements.txt           # Zależności
```

## 🔮 Co dalej?

### Krótkoterminowe (1-2 miesiące)
- **Test A/B kampanii** - Implementacja rekomendacji z analizy
- **Monitoring modeli** - Wdrożenie systemu monitorowania driftu
- **Optymalizacja** - Strojenie hiperparametrów modeli

### Średnioterminowe (3-6 miesięcy)
- **Rozszerzenie segmentacji** - Implementacja UMAP + Gaussian Mixture Models
- **Nowe cechy** - Dodanie cech behawioralnych i temporalnych
- **Automatyzacja** - Pipeline CI/CD dla retrenowania modeli

### Długoterminowe (6+ miesięcy)
- **Real-time scoring** - Wdrożenie systemu predykcji w czasie rzeczywistym
- **Personalizacja** - Indywidualne rekomendacje produktów
- **Ekspansja** - Analiza innych kategorii produktów i rynków

## 📞 Kontakt

Projekt stworzony jako portfolio do demonstracji umiejętności w zakresie:
- Data Science i Machine Learning
- Interaktywnych aplikacji webowych
- Analizy biznesowej i rekomendacji strategicznych

---

**Status:** ✅ Gotowe do użycia  
**Wersja:** 1.0.0  
**Ostatnia aktualizacja:** 2024