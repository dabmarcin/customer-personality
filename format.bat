@echo off
REM Skrypt formatowania kodu Python dla Windows
REM Używa black do formatowania i isort do sortowania importów

echo 🔧 Formatowanie kodu Python...

REM Sprawdź czy black i isort są zainstalowane
black --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Black nie jest zainstalowany. Zainstaluj: pip install black
    exit /b 1
)

isort --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ isort nie jest zainstalowany. Zainstaluj: pip install isort
    exit /b 1
)

REM Formatuj kod używając black
echo 📝 Formatowanie kodu z black...
black app/ utils/ --line-length 88 --target-version py311

REM Sortuj importy używając isort
echo 📦 Sortowanie importów z isort...
isort app/ utils/ --profile black --line-length 88

echo ✅ Formatowanie zakończone!
echo 💡 Sprawdź zmiany przed commitem: git diff
