"""Rutas y parámetros globales. Todo relativo a este archivo: funciona igual en Windows y Fedora."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TABLAS = DATA / "tablas"
CACHE = DATA / "cache"
RUNS = ROOT / "runs"

# Dataset AcmeAI/BMGF: vive fuera del repo, al lado de bovinovision/ (sobreescribible con ACMEAI_DIR)
ACMEAI = Path(os.environ.get(
    "ACMEAI_DIR",
    ROOT.parent / "www.acmeai.tech Dataset - BMGF-LivestockWeight-CV",
))

# Dataset propio (campo, 8/10 y 22/10 de 2026): vive al lado de bovinovision/, las fotos no se versionan
PROPIO = Path(os.environ.get("PROPIO_DIR", ROOT.parent / "dataset_propio"))

# Dataset de prueba (6/10): animales distintos de los del dataset propio, para medir el modelo final
PRUEBA = Path(os.environ.get("PRUEBA_DIR", ROOT.parent / "dataset_prueba"))

SEED = 42
SPLIT_FRACCIONES = {"train": 0.70, "val": 0.15, "test": 0.15}

# Bandas de peso (kg) para reportar el error por rango; siempre junto al baseline de la mediana
BANDAS_PESO = [0, 100, 200, 300, 10_000]

for _d in (TABLAS, CACHE, RUNS):
    _d.mkdir(parents=True, exist_ok=True)

# Jornadas de campo del dataset propio. `carpeta` (= "<dia>pesos") es la que figura en pesajes_leidos.csv; las rutas son
# relativas a PROPIO. El 6/11 hubo dos salidas de la manga (un fotógrafo en cada una): dos carpetas de vacas.
JORNADAS = {
    "8-10": {"id": "20261008", "pantallas": "8-10pesos", "vacas": ["8-10vacas"]},
    "22-10": {"id": "20261022", "pantallas": "22-10pesos", "vacas": ["22-10vacas"]},
    "6-11": {"id": "20261106", "pantallas": "6-11 pesajes/pesos_6-11/fotos_viernes_6_11_26",
             "vacas": ["6-11 pesajes/vacas 6-11 carlino/06-11-2026", "6-11 pesajes/vacas 6-11 dipi"]},
}

