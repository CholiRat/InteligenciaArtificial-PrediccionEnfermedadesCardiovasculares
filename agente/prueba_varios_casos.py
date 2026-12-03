"""Sanity check: correr predecir_riesgo() sobre una muestra de casos reales
y comparar contra la etiqueta real, para confirmar que el pipeline de
inferencia (carga de artefactos, imputacion, normalizacion, prediccion) esta
bien armado.

OJO: esto NO es una evaluacion valida del modelo (el modelo final se entreno
con TODO el dataset, incluyendo estas mismas filas), asi que el accuracy de
aqui va a salir mejor que el AUROC real reportado en metrics_xgboost.csv.
Es solo para confirmar que el pipeline en vivo no esta roto.
"""
import sys

import numpy as np
import pandas as pd

sys.path.append("..")
from scripts import pipeline as pl
from herramienta_prediccion import predecir_riesgo, _columnas

N_MUESTRA = 500
SEED_MUESTRA = 7

df = pd.read_csv("../Dataset/brfss_2024_cvd_fairness_clean.csv")
df = pl.construir_target(df)
muestra = df.sample(n=N_MUESTRA, random_state=SEED_MUESTRA).reset_index(drop=True)

aciertos = 0
probas = []
reales = []

for _, fila in muestra.iterrows():
    caso = {col: fila[col] for col in _columnas}
    resultado = predecir_riesgo(caso)
    pred = 1 if resultado["clasificacion"] == "riesgo" else 0
    real = int(fila[pl.TARGET_COL])

    aciertos += int(pred == real)
    probas.append(resultado["probabilidad_riesgo"])
    reales.append(real)

from sklearn.metrics import roc_auc_score, confusion_matrix

accuracy = aciertos / N_MUESTRA
auroc = roc_auc_score(reales, probas)
matriz = confusion_matrix(reales, [1 if p >= 0.5 else 0 for p in probas])

print(f"Muestra: {N_MUESTRA} casos reales (del dataset completo)")
print(f"Accuracy: {accuracy:.4f}")
print(f"AUROC: {auroc:.4f}  (referencia CV: 0.8071, ver results/metrics_xgboost.csv)")
print("Matriz de confusion [[VN, FP], [FN, VP]]:")
print(matriz)
