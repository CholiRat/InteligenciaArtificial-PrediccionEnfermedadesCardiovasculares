"""Experimentos complementarios de Random Forest (revision de la Etapa 2):

1. Codificacion de categoricas: codigos originales frente a one-hot.
2. Origen de la brecha por raza: que cambia al quitar los atributos de raza,
   al reemplazar SMOTENC por class_weight y al no balancear.

Todas las variantes usan los hiperparametros ya elegidos en
04_random_forest.ipynb y los mismos 5 pliegues; no se ajusta nada aqui. Guarda
las probabilidades de prueba de cada variante y pliegue en
data_procesada/experimentos_rf/ (no se sube al repositorio). El analisis esta
en notebooks/07_rf_onehot_y_raza.ipynb.

Requiere el cache de preprocesar_pliegues.py. Se puede interrumpir y volver a
correr: los pliegues ya guardados se saltan.

    python scripts/experimentos_rf.py                    # todas las variantes
    python scripts/experimentos_rf.py onehot sin_raza    # solo algunas
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

import pipeline as pl

AQUI = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(AQUI, "..", "data_procesada")
OUT_DIR = os.path.join(DATA_DIR, "experimentos_rf")

N_PLIEGUES = 5
N_ARBOLES = 300
TAMANO_BLOQUE = 25  # mismo esquema por bloques (y mismas semillas) que 04_random_forest.ipynb
PARAMS = dict(max_depth=None, min_samples_leaf=1, max_features="sqrt")

# _HISPANC repite la categoria 8 de _RACE, asi que quitar solo _RACE no quitaria la etnia.
COLUMNAS_RAZA = ["_RACE", "_HISPANC"]

# variante -> (archivo de train, class_weight, one-hot, columnas excluidas)
VARIANTES = {
    "base": ("fold_{i}_train.parquet", None, False, []),
    "onehot": ("fold_{i}_train.parquet", None, True, []),
    "sin_raza": ("fold_{i}_train.parquet", None, False, COLUMNAS_RAZA),
    "class_weight": ("fold_{i}_train_sin_smotenc.parquet", "balanced", False, []),
    "sin_balanceo": ("fold_{i}_train_sin_smotenc.parquet", None, False, []),
}


def cargar(nombre):
    tabla = pd.read_parquet(os.path.join(DATA_DIR, nombre))
    y = tabla.pop(pl.TARGET_COL).to_numpy()
    return tabla, y


def a_onehot(X_train, X_test):
    """One-hot de todas las categoricas, ajustado solo con el train del pliegue
    (mismo conjunto de columnas que en los notebooks de LR y SVM)."""
    categoricas = [c for c in X_train.columns if c not in pl.CONTINUOUS_COLS]
    codificador = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    codificador.fit(X_train[categoricas])

    def transformar(X):
        return np.hstack([X[pl.CONTINUOUS_COLS].to_numpy(np.float32), codificador.transform(X[categoricas])])

    return transformar(X_train), transformar(X_test)


def predecir(variante, i):
    archivo, class_weight, onehot, excluidas = VARIANTES[variante]
    X_train, y_train = cargar(archivo.format(i=i))
    X_test, y_test = cargar(f"fold_{i}_test.parquet")
    X_train, X_test = X_train.drop(columns=excluidas), X_test.drop(columns=excluidas)
    if onehot:
        X_train, X_test = a_onehot(X_train, X_test)
    else:
        X_train, X_test = X_train.to_numpy(np.float32), X_test.to_numpy(np.float32)
    gc.collect()

    proba, nodos = np.zeros(len(y_test)), 0
    for k in range(N_ARBOLES // TAMANO_BLOQUE):
        bloque = RandomForestClassifier(**PARAMS, n_estimators=TAMANO_BLOQUE, class_weight=class_weight,
                                        n_jobs=-1, random_state=pl.RANDOM_STATE + k)
        bloque.fit(X_train, y_train)
        proba += bloque.predict_proba(X_test)[:, 1] * TAMANO_BLOQUE
        nodos += sum(a.tree_.node_count for a in bloque.estimators_)
        del bloque
        gc.collect()
    return y_test, proba / N_ARBOLES, X_train.shape[1], nodos / N_ARBOLES


def main(variantes):
    os.makedirs(OUT_DIR, exist_ok=True)
    for variante in variantes:
        for i in range(N_PLIEGUES):
            ruta = os.path.join(OUT_DIR, f"{variante}_{i}.parquet")
            if os.path.exists(ruta):
                continue
            inicio = time.time()
            y, proba, n_columnas, nodos = predecir(variante, i)
            segundos = time.time() - inicio
            pd.DataFrame({"y": y, "proba": proba, "n_columnas": n_columnas, "nodos_por_arbol": nodos,
                          "segundos": segundos}).to_parquet(ruta, index=False)
            print(f"{variante} pliegue {i}: AUROC={roc_auc_score(y, proba):.4f} ({segundos:.0f}s)", flush=True)


if __name__ == "__main__":
    pedidas = sys.argv[1:] or list(VARIANTES)
    desconocidas = set(pedidas) - set(VARIANTES)
    if desconocidas:
        sys.exit(f"variantes desconocidas: {sorted(desconocidas)}; disponibles: {list(VARIANTES)}")
    main(pedidas)
