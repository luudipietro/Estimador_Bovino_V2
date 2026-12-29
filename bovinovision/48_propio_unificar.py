"""Dataset propio, etapa 4b: junta TODAS las fotos argentinas utilizables en un solo manifiesto de entrenamiento.

  - dataset_propio/  (8/10, 22/10 y 6/11): las fotos `incluida` de fotos.csv (salida de 43_propio_curar.py)
  - dataset_prueba/  (6/10): solo las de pareo confiable (`incluida`) que además son laterales completas, el mismo
    criterio de calidad que las otras jornadas. OJO: al entrenar con ellas, la jornada del 6/10 deja de ser un test
    independiente. Para reservarla:  --sin-prueba

No copia fotos: `archivo_curado` es la ruta relativa a dataset_propio/. Salida: dataset_propio/entrenamiento.csv
Uso:  uv run python 48_propio_unificar.py
"""
import argparse

import pandas as pd

import config

COLS = ["archivo_curado", "animal_id", "peso_kg", "dia", "lote", "telefono", "pesaje_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-prueba", action="store_true", help="dejar el 6/10 afuera, como test independiente")
    a = ap.parse_args()
    texto = {"animal_id": str}

    propio = pd.read_csv(config.PROPIO / "fotos.csv", dtype=texto)
    # lote = jornada + sector de salida (el 6/11 hubo dos, con fondo, teléfono y pesos distintos)
    sector = propio.foto.str.extract(r"vacas 6-11 (\w+)/", expand=False)
    propio["lote"] = propio.dia.where(sector.isna(), propio.dia + " " + sector.fillna(""))
    partes = [propio[propio.uso == "incluida"][COLS]]
    if not a.sin_prueba:
        p = pd.read_csv(config.PRUEBA / "fotos.csv", dtype=texto)
        p = p[(p.uso == "incluida") & p.lateral_completo.astype(bool)].copy()
        p["archivo_curado"] = "../dataset_prueba/" + p.archivo_curado
        p["lote"] = p.dia
        partes.append(p[COLS])
    d = pd.concat(partes, ignore_index=True).sort_values(["dia", "archivo_curado"])

    faltan = [r for r in d.archivo_curado if not (config.PROPIO / r).exists()]
    assert not faltan, f"faltan {len(faltan)} fotos en disco, ej. {faltan[:3]}"
    assert d.archivo_curado.is_unique, "foto repetida"
    assert d.groupby("animal_id").peso_kg.nunique().max() == 1, "un animal con dos pesos distintos"
    d.to_csv(config.PROPIO / "entrenamiento.csv", index=False)

    an = d.drop_duplicates("animal_id")
    print(f"entrenamiento.csv: {len(an)} animales, {len(d)} fotos, {an.peso_kg.min():.0f}-{an.peso_kg.max():.0f} kg")
    print(d.groupby("dia").agg(animales=("animal_id", "nunique"), fotos=("animal_id", "size"),
                               kg_min=("peso_kg", "min"), kg_max=("peso_kg", "max")).to_string())
    bandas = pd.cut(an.peso_kg, [0, 150, 200, 250, 300, 350, 400, 450, 500, 600], right=False)
    med = an.groupby("lote").peso_kg.transform("median")
    print(an.groupby("lote").peso_kg.agg(["size", "min", "median", "max"]).to_string())
    print(f"referencia 'mediana del lote' (sin mirar la vaca, solo saber dónde se sacó la foto): MAPE "
          f"{((an.peso_kg - med).abs() / an.peso_kg).mean() * 100:.1f}%")
    print("\nanimales por banda de peso:")
    print(an.groupby(bandas, observed=False).size().to_string())
    print(f"\nreferencia 'predecir siempre la mediana' ({an.peso_kg.median():.0f} kg): MAPE "
          f"{((an.peso_kg - an.peso_kg.median()).abs() / an.peso_kg).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
