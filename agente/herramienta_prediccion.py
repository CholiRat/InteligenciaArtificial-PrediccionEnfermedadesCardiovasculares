"""Herramienta de prediccion en vivo para el agente: carga el XGBoost final
y devuelve el riesgo cardiovascular predicho + la explicacion SHAP del caso.
"""
import sys

import joblib
import numpy as np
import pandas as pd
import shap
import shap.explainers._tree as _shap_tree

sys.path.append("..")
from scripts import pipeline as pl

# Parche: xgboost>=2.1 serializa base_score como "[5E-1]" (string con corchetes),
# pero shap==0.49.1 espera un string de numero plano y lanza
# "ValueError: could not convert string to float: '[5E-1]'" al crear el
# TreeExplainer. Se corrige el valor justo despues de decodificar el modelo,
# sin tocar el resto del parseo de shap.
_decode_original = _shap_tree.decode_ubjson_buffer


def _decode_corregido(fd):
    jmodel = _decode_original(fd)
    parametros = jmodel["learner"]["learner_model_param"]
    base_score = parametros["base_score"]
    if isinstance(base_score, str) and base_score.startswith("["):
        parametros["base_score"] = base_score.strip("[]")
    return jmodel


_shap_tree.decode_ubjson_buffer = _decode_corregido

MODELO_DIR = "modelo"

_modelo = joblib.load(f"{MODELO_DIR}/xgboost_final.joblib")
_scaler = joblib.load(f"{MODELO_DIR}/scaler_final.joblib")
_pools_imputacion = joblib.load(f"{MODELO_DIR}/imputacion_final.joblib")
_columnas = joblib.load(f"{MODELO_DIR}/columnas_final.joblib")
_explainer = shap.TreeExplainer(_modelo)
_rng = np.random.default_rng(pl.RANDOM_STATE)

# Validacion de entrada, segun Dataset/diccionario_datos.md. Un valor que no
# calce (categoria fuera de rango, numero absurdo, texto donde se espera un
# numero) se descarta y el campo se trata como no proporcionado (se imputa),
# en vez de dejar que un dato basura entre crudo al modelo.
CATEGORIAS_VALIDAS = {
    "_SEX": {1, 2},
    "_RACE": {1, 2, 3, 4, 5, 6, 7, 8},
    "_HISPANC": {1, 2},
    "EDUCA": {1, 2, 3, 4, 5, 6},
    "_INCOMG1": {1, 2, 3, 4, 5, 6, 7},
    "MARITAL": {1, 2, 3, 4, 5, 6},
    "VETERAN3": {1, 2},
    "EMPLOY1": {1, 2, 3, 4, 5, 6, 7, 8},
    "RENTHOM1": {1, 2, 3},
    "PRIMINS2": set(range(1, 10)),
    "MEDCOST1": {1, 2},
    "DIABETE4": {1, 2, 3, 4},
    "CHCKDNY2": {1, 2},
    "HAVARTH4": {1, 2},
    "ADDEPEV3": {1, 2},
    "CHCCOPD3": {1, 2},
    "ASTHMA3": {1, 2},
    "_SMOKER3": {1, 2, 3, 4},
    "_RFDRHV9": {1, 2},
    "_TOTINDA": {1, 2},
    "GENHLTH": {1, 2, 3, 4, 5},
    "_AGEG5YR": set(range(1, 14)),
}

RANGOS_VALIDOS = {
    "_AGE80": (18, 80),
    "WEIGHT2": (20, 300),   # kg
    "HEIGHT3": (100, 250),  # cm
    "_BMI5": (10, 80),
    "_DRNKWK3": (0, 300),
    "PHYSHLTH": (0, 30),
    "MENTHLTH": (0, 30),
}


def _valor_valido(col, valor):
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    if col in CATEGORIAS_VALIDAS:
        try:
            valor = int(valor)
        except (TypeError, ValueError):
            return None
        return valor if valor in CATEGORIAS_VALIDAS[col] else None
    if col in RANGOS_VALIDOS:
        try:
            valor = float(valor)
        except (TypeError, ValueError):
            return None
        minimo, maximo = RANGOS_VALIDOS[col]
        return valor if minimo <= valor <= maximo else None
    return valor


def predecir_riesgo(datos_paciente: dict) -> dict:
    """Recibe un dict con (algunas o todas) las 30 columnas crudas del dataset
    y devuelve la probabilidad de riesgo cardiovascular junto con las 5
    variables que mas influyeron en esa prediccion especifica (SHAP).

    Los valores invalidos (categoria fuera de catalogo, numero fuera de rango
    razonable) se descartan silenciosamente y se imputan, en vez de usarse
    tal cual; se reportan en 'campos_descartados' para que el agente pueda
    avisarle a la persona."""
    fila = pd.DataFrame([{col: np.nan for col in _columnas}])
    campos_descartados = []
    campos_imputados = []

    for col in _columnas:
        crudo = datos_paciente.get(col)
        validado = _valor_valido(col, crudo)
        if crudo is not None and validado is None:
            campos_descartados.append(col)
        fila.at[0, col] = validado if validado is not None else np.nan

    for col in _columnas:
        if pd.isna(fila.at[0, col]):
            fila.at[0, col] = _rng.choice(_pools_imputacion[col])
            campos_imputados.append(col)

    fila[pl.CONTINUOUS_COLS] = _scaler.transform(fila[pl.CONTINUOUS_COLS])

    proba = float(_modelo.predict_proba(fila)[0, 1])
    shap_values = _explainer.shap_values(fila)[0]

    top5_idx = np.argsort(np.abs(shap_values))[::-1][:5]
    principales_factores = [
        {"variable": _columnas[i], "impacto_shap": round(float(shap_values[i]), 4)}
        for i in top5_idx
    ]

    return {
        "probabilidad_riesgo": round(proba, 4),
        "clasificacion": "riesgo" if proba >= 0.5 else "sin riesgo",
        "principales_factores": principales_factores,
        "campos_proporcionados": len(_columnas) - len(campos_imputados),
        "campos_imputados": len(campos_imputados),
        "campos_descartados_por_invalidos": campos_descartados,
    }


if __name__ == "__main__":
    df = pd.read_csv("../Dataset/brfss_2024_cvd_fairness_clean.csv")
    df = pl.construir_target(df)
    fila_real = df.iloc[100].to_dict()

    caso_prueba = {col: fila_real[col] for col in _columnas}
    caso_prueba["HEIGHT3"] = None  # forzar el camino de imputacion

    resultado = predecir_riesgo(caso_prueba)
    print("Prediccion:", resultado)
    print("Riesgo real (etiqueta verdadera de esta fila):", fila_real[pl.TARGET_COL])
