# yousFootML — une image pour l'API (FastAPI), le dashboard (Streamlit) et le pipeline d'entraînement.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que requirements.txt ne change pas.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Code, données nettoyées et modèles entraînés (versionnés dans le dépôt : l'image démarre sans réentraînement).
COPY src/ src/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY sql/ sql/
COPY models/ models/
COPY data/processed/ data/processed/

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p data/raw \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8001 8501

# Par défaut : l'API. docker-compose.yml lance aussi le dashboard et, sur demande, le pipeline.
# PORT est fourni par les hébergeurs (Render) ; 8001 en local.
CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8001}"]
