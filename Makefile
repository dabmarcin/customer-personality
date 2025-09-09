# Makefile dla Customer Personality Analysis

.PHONY: help install format lint test run clean

# Domyślny target
help:
	@echo "📈 Customer Personality Analysis - Dostępne komendy:"
	@echo ""
	@echo "  install    - Zainstaluj zależności"
	@echo "  format     - Sformatuj kod (black + isort)"
	@echo "  lint       - Sprawdź jakość kodu"
	@echo "  test       - Uruchom testy"
	@echo "  run        - Uruchom aplikację"
	@echo "  clean      - Wyczyść pliki tymczasowe"
	@echo ""

# Instalacja zależności
install:
	@echo "📦 Instalowanie zależności..."
	pip install -r requirements.txt

# Formatowanie kodu
format:
	@echo "🔧 Formatowanie kodu..."
	black app/ utils/ --line-length 88 --target-version py311
	isort app/ utils/ --profile black --line-length 88
	@echo "✅ Formatowanie zakończone!"

# Sprawdzenie jakości kodu
lint:
	@echo "🔍 Sprawdzanie jakości kodu..."
	black app/ utils/ --check --line-length 88
	isort app/ utils/ --check-only --profile black
	@echo "✅ Sprawdzanie zakończone!"

# Uruchomienie testów
test:
	@echo "🧪 Uruchamianie testów..."
	python -m pytest tests/ -v

# Uruchomienie aplikacji
run:
	@echo "🚀 Uruchamianie aplikacji..."
	streamlit run app/Home.py

# Czyszczenie plików tymczasowych
clean:
	@echo "🧹 Czyszczenie plików tymczasowych..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	@echo "✅ Czyszczenie zakończone!"
