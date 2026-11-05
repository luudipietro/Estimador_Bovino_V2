# Contexto de build: la raíz de Estimador_Bovino_V2 (el servicio depende de ../estimador por ruta).
#   docker build -f servicio-estimacion/Dockerfile .
FROM python:3.13-slim

# ultralytics/opencv necesitan estas libs del sistema
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Misma estructura de carpetas que el repo: servicio-estimacion/ y estimador/ son hermanas
WORKDIR /app
COPY estimador/ estimador/
COPY servicio-estimacion/pyproject.toml servicio-estimacion/uv.lock servicio-estimacion/.python-version servicio-estimacion/
COPY servicio-estimacion/src/ servicio-estimacion/src/

WORKDIR /app/servicio-estimacion
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
RUN uv sync --frozen --no-dev

# Los pesos (.pt) NO van en la imagen (ver AGENTS.md): se bajan en un volumen con
#   docker compose run --rm estimador python ../estimador/descargar_modelos.py

RUN useradd --create-home app && chown -R app:app /app
USER app

ENV PATH="/app/servicio-estimacion/.venv/bin:$PATH"
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8001/salud || exit 1

CMD ["uvicorn", "bv_estimacion.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
