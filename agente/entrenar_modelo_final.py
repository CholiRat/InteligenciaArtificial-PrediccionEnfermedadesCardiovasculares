"""Entrena el modelo XGBoost "oficial" del agente, usando TODO el dataset
disponible (no un pliegue), con los hiperparametros ya elegidos en
notebooks/03_xgboost.ipynb. La validacion cruzada de la Etapa 2 ya evaluo
el desempeno del modelo; este script solo produce el artefacto final para
inferencia en vivo.

Guarda en agente/modelo/ :
- xgboost_final.joblib   (modelo entrenado)
- scaler_final.joblib    (MinMaxScaler ajustado con las columnas continuas)
- imputacion_final.joblib (pool de valores observados por columna, para
  poder imputar proporcionalmente un caso nuevo con nulos)
- columnas_final.joblib  (orden exacto de columnas que espera el modelo)
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

sys.path.append("..")
from scripts import pipeline as pl

MEJORES_HIPERPARAMETROS = dict(n_estimators=300, max_depth=8, learning_rate=0.1)
SALIDA_DIR = "modelo"

df = pd.read_csv("../Dataset/brfss_2024_cvd_fairness_clean.csv")
df = pl.construir_target(df)
X, y, _ = pl.separar_X_y_protegidas(df)
print("dataset completo:", X.shape, "| balance:", y.value_counts().to_dict())

# Imputacion proporcional: se guarda el pool de valores observados por columna
# (mismo metodo que pl.imputar_proporcional, pero reutilizable en inferencia).
MAX_POOL = 5000  # submuestra para no guardar columnas enteras (100+ MB); preserva la distribucion empirica
rng = np.random.default_rng(pl.RANDOM_STATE)
pools_imputacion = {}
X_imputado = X.copy()
for col in X.columns:
    observados = X[col].dropna().to_numpy()
    pools_imputacion[col] = (
        observados if observados.size <= MAX_POOL
        else rng.choice(observados, size=MAX_POOL, replace=False)
    )
    mascara = X_imputado[col].isna()
    if mascara.any():
        X_imputado.loc[mascara, col] = rng.choice(observados, size=mascara.sum())

# Normalizacion: MinMaxScaler ajustado con todo el dataset.
scaler = MinMaxScaler()
X_imputado[pl.CONTINUOUS_COLS] = scaler.fit_transform(X_imputado[pl.CONTINUOUS_COLS])

# Balanceo con SMOTENC, igual que en el resto del proyecto.
print("aplicando SMOTENC...")
X_bal, y_bal = pl.aplicar_smote(X_imputado, y, random_state=pl.RANDOM_STATE)
print("balanceado:", X_bal.shape, "| balance:", y_bal.value_counts().to_dict())

modelo = XGBClassifier(
    **MEJORES_HIPERPARAMETROS,
    tree_method="hist",
    random_state=pl.RANDOM_STATE,
    eval_metric="logloss",
)
modelo.fit(X_bal, y_bal)
print("modelo entrenado.")

os.makedirs(SALIDA_DIR, exist_ok=True)
joblib.dump(modelo, f"{SALIDA_DIR}/xgboost_final.joblib")
joblib.dump(scaler, f"{SALIDA_DIR}/scaler_final.joblib")
joblib.dump(pools_imputacion, f"{SALIDA_DIR}/imputacion_final.joblib")
joblib.dump(list(X.columns), f"{SALIDA_DIR}/columnas_final.joblib")
print("artefactos guardados en", SALIDA_DIR)
