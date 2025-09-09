#!/bin/bash

# Skrypt formatowania kodu Python
# Używa black do formatowania i isort do sortowania importów

echo "🔧 Formatowanie kodu Python..."

# Sprawdź czy black i isort są zainstalowane
if ! command -v black &> /dev/null; then
    echo "❌ Black nie jest zainstalowany. Zainstaluj: pip install black"
    exit 1
fi

if ! command -v isort &> /dev/null; then
    echo "❌ isort nie jest zainstalowany. Zainstaluj: pip install isort"
    exit 1
fi

# Formatuj kod używając black
echo "📝 Formatowanie kodu z black..."
black app/ utils/ --line-length 88 --target-version py311

# Sortuj importy używając isort
echo "📦 Sortowanie importów z isort..."
isort app/ utils/ --profile black --line-length 88

echo "✅ Formatowanie zakończone!"
echo "💡 Sprawdź zmiany przed commitem: git diff"
