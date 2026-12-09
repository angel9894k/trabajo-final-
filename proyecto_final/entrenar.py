"""
entrenar.py
-----------
Entrena el clasificador del nivel SNII (Investigadoras e Investigadores del SNII, S191, 2024)
con datos abiertos de datos.gob.mx (categoría: Ciencia y tecnología).

Uso:
    python entrenar.py

Salidas:
    data/snii_reducido.csv   -> base limpia SIN nombres ni apellidos (la usa la app)
    model/modelo_snii.pkl    -> pipeline completo de scikit-learn
    model/metricas.json      -> accuracy, reporte por clase y matriz de confusión
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

BASE = Path(__file__).parent
CSV_ORIGINAL = BASE / "data" / "base_snii-s191_2024.csv"
CSV_REDUCIDO = BASE / "data" / "snii_reducido.csv"
MODELO_PKL = BASE / "model" / "modelo_snii.pkl"
METRICAS_JSON = BASE / "model" / "metricas.json"

# Variable objetivo (y) y variables de entrada (X)
TARGET = "nivel_distincion"
CAT_COLS = [
    "grado_estudios",
    "entidad",
    "area_conocimiento",
    "institucion",
    "tipo_apoyo",
    "otros_apoyos",
]
NUM_COLS = ["anio_ingreso", "anios_vigencia", "monto_anual"]
FEATURES = CAT_COLS + NUM_COLS
TOP_INSTITUCIONES = 30  # las demás se agrupan en "OTRA"


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza con pandas: tipos, fechas, nulos y columnas derivadas."""
    df = df.copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.upper()
    df = df[df[TARGET].isin(["C", "1", "2", "3", "E"])]

    # Fechas de vigencia -> año de ingreso y duración en años
    ini = pd.to_datetime(df["fecha_inicio_vig"], errors="coerce")
    fin = pd.to_datetime(df["fecha_termino_vig"], errors="coerce", dayfirst=True)
    df["anio_ingreso"] = ini.dt.year
    df["anios_vigencia"] = ((fin - ini).dt.days / 365).round(1)

    # Montos: sin apoyo económico = 0; no se permiten negativos
    df["monto_anual"] = df["monto_anual"].fillna(0).clip(lower=0)

    # Institución: se agrupan las menos frecuentes
    top = df["inst_adscrip"].value_counts().head(TOP_INSTITUCIONES).index
    df["institucion"] = np.where(df["inst_adscrip"].isin(top), df["inst_adscrip"], "OTRA")
    df = df.rename(columns={"entidad_federativa_inst_adscrip": "entidad"})

    df["grado_estudios"] = df["grado_estudios"].fillna("Sin Informacion")
    df = df.dropna(subset=["anio_ingreso", "anios_vigencia"])

    columnas = FEATURES + [TARGET]
    return df[columnas].reset_index(drop=True)


def main() -> None:
    # Se lee con dtype str en el nivel: mezcla números (1,2,3) y letras (C,E)
    crudo = pd.read_csv(CSV_ORIGINAL, encoding="utf-8-sig", dtype={TARGET: str})
    print(f"Filas originales: {len(crudo):,}  |  columnas: {crudo.shape[1]}")

    df = limpiar(crudo)
    df.to_csv(CSV_REDUCIDO, index=False, encoding="utf-8")  # sin nombres (privacidad)
    print(f"Filas después de limpieza: {len(df):,}")
    print(df[TARGET].value_counts(normalize=True).round(3).to_dict())

    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS)],
        remainder="passthrough",
    )
    # Con OrdinalEncoder + categorical_features el árbol trata las categorías como tales
    mascara_cat = [True] * len(CAT_COLS) + [False] * len(NUM_COLS)
    modelo = Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                HistGradientBoostingClassifier(
                    categorical_features=mascara_cat,
                    max_iter=250,
                    learning_rate=0.08,
                    random_state=42,
                ),
            ),
        ]
    )
    modelo.fit(X_tr, y_tr)

    pred = modelo.predict(X_te)
    acc = accuracy_score(y_te, pred)
    clases = list(modelo.classes_)
    print(f"\nAccuracy en prueba: {acc:.4f}")
    print(classification_report(y_te, pred, digits=3))
    assert acc >= 0.80, "El modelo no alcanza 80% de accuracy"

    joblib.dump(modelo, MODELO_PKL, compress=3)
    metricas = {
        "accuracy": round(float(acc), 4),
        "n_total": int(len(df)),
        "n_entrenamiento": int(len(X_tr)),
        "n_prueba": int(len(X_te)),
        "clases": clases,
        "reporte": classification_report(y_te, pred, output_dict=True, digits=4),
        "matriz_confusion": confusion_matrix(y_te, pred, labels=clases).tolist(),
        "features": FEATURES,
    }
    METRICAS_JSON.write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModelo guardado en {MODELO_PKL.name} ({MODELO_PKL.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
