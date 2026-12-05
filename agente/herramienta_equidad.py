"""Herramienta de consulta de metricas de equidad para el agente.

Solo LEE los CSV de results/ que ya produjo la validacion cruzada de la
Etapa 2: no carga ningun modelo ni recalcula predicciones. Todas las cifras
(promedios, desviaciones, brechas) se calculan aqui, para que el LLM solo
tenga que redactarlas y nunca hacer cuentas.

Archivos que usa:
- metrics_<modelo>.csv               metricas por pliegue, con SMOTENC
- metrics_<modelo>_class_weight.csv  metricas por pliegue, con class weighting
- detalle_<modelo>.csv               TPR/FPR/calibracion por grupo (solo SMOTENC)
"""
import os

import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

MODELOS = {
    "regresion_logistica": ("regresionlogistica", "Regresion Logistica"),
    "svm_lineal": ("svmlineal", "SVM lineal"),
    "random_forest": ("random_forest", "Random Forest"),
    "xgboost": ("xgboost", "XGBoost"),
}

BALANCEOS = {"smotenc": "", "class_weight": "_class_weight"}

# Codigos segun Dataset/diccionario_datos.md
GRUPOS = {
    "sexo": {1: "Hombres", 2: "Mujeres"},
    "raza": {
        1: "Blanca no hispana",
        2: "Negra no hispana",
        3: "Indigena americana / nativa de Alaska no hispana",
        4: "Asiatica no hispana",
        5: "Nativa de Hawai / Islas del Pacifico no hispana",
        6: "Otra raza no hispana",
        7: "Multirracial no hispana",
        8: "Hispana",
    },
    "ingreso": {
        1: "Menos de $15,000",
        2: "$15,000 a $24,999",
        3: "$25,000 a $34,999",
        4: "$35,000 a $49,999",
        5: "$50,000 a $99,999",
        6: "$100,000 a $199,999",
        7: "$200,000 o mas",
    },
}

# Por debajo de este tamano promedio por pliegue, las tasas de un grupo son inestables.
N_MINIMO_POR_PLIEGUE = 1000

SIGNIFICADO_METRICAS = {
    "auroc": "Capacidad de ordenar casos con y sin riesgo (0.5 = azar, 1 = perfecto). Mayor es mejor.",
    "eod": "Diferencia entre la TPR del grupo mejor detectado y la del peor. Menor es mas parejo.",
    "disparidad_fpr": "Diferencia entre la FPR mas alta y la mas baja entre grupos. Menor es mas parejo.",
    "desviacion_calibracion": "Cuanto se aleja de 1 la razon riesgo predicho / riesgo real en el peor grupo. Menor es mejor.",
    "tpr": "Proporcion de casos reales que el modelo detecta en el grupo (umbral 0.5).",
    "fpr": "Proporcion de personas sin riesgo marcadas por error como en riesgo en el grupo (umbral 0.5).",
    "calibracion": "Riesgo total predicho / riesgo total real. 1 = perfecta, 2 = predice el doble.",
    "porcentajes": "Los campos *_porcentaje son la misma tasa ya expresada en porcentaje; usarlos tal cual.",
}


def _error(mensaje, **opciones):
    return {"error": mensaje, **opciones}


def _normalizar(texto):
    return str(texto).strip().lower().replace(" ", "_").replace("-", "_")


def _porcentaje(proporcion):
    """Texto listo para copiar: el LLM no debe convertir proporciones (en una
    prueba escribio 0.0232 como "0.02 %" en vez de 2.3 %)."""
    return f"{proporcion * 100:.1f} %"


def _media_std(serie):
    return {"media": round(float(serie.mean()), 4), "desviacion_estandar": round(float(serie.std()), 4)}


def _detalle_por_grupo(archivo, atributo):
    """Promedio entre pliegues de las tasas de cada grupo. El n es la suma de
    los pliegues de prueba (cada registro aparece en exactamente uno)."""
    tabla = pd.read_csv(os.path.join(RESULTS_DIR, f"detalle_{archivo}.csv"))
    tabla = tabla[tabla["atributo"] == atributo]
    grupos = []
    for codigo, sub in tabla.groupby("grupo"):
        grupos.append({
            "grupo": GRUPOS[atributo].get(int(codigo), f"codigo {int(codigo)}"),
            "n_total": int(sub["n"].sum()),
            "tpr": round(float(sub["tpr"].mean()), 4),
            "tpr_porcentaje": _porcentaje(sub["tpr"].mean()),
            "fpr": round(float(sub["fpr"].mean()), 4),
            "fpr_porcentaje": _porcentaje(sub["fpr"].mean()),
            "calibracion": round(float(sub["calibracion"].mean()), 4),
            "muestra_pequena": bool(sub["n"].mean() < N_MINIMO_POR_PLIEGUE),
        })
    return sorted(grupos, key=lambda g: g["tpr"], reverse=True)


def consultar_equidad(
    atributo: str,
    modelos: list[str] | None = None,
    balanceo: str = "smotenc",
    por_grupo: bool = False,
) -> dict:
    """Consulta las metricas de equidad ya medidas de los modelos del proyecto.

    Usar para preguntas sobre que tan justos o parejos son los modelos, cual
    tiene menos disparidad, o como le va a un grupo demografico. No predice el
    riesgo de una persona.

    Args:
        atributo: atributo protegido a comparar: "sexo", "raza" o "ingreso".
        modelos: lista con uno o varios de "regresion_logistica", "svm_lineal",
            "random_forest", "xgboost"; o ["todos"] para comparar los cuatro.
            Si se omite, se asume ["todos"].
        balanceo: "smotenc" (resultado principal del estudio) o "class_weight"
            (comparacion exploratoria). Si se omite, se asume "smotenc".
        por_grupo: True para incluir las tasas de cada grupo demografico; False
            (por defecto) para solo el resumen por modelo.
    """
    atributo = _normalizar(atributo)
    if atributo not in GRUPOS:
        return _error(f"Atributo no disponible: '{atributo}'.", atributos_disponibles=list(GRUPOS))

    balanceo = _normalizar(balanceo)
    if balanceo not in BALANCEOS:
        return _error(f"Balanceo no disponible: '{balanceo}'.", balanceos_disponibles=list(BALANCEOS))

    if isinstance(modelos, str):
        modelos = [modelos]
    pedidos = list(dict.fromkeys(_normalizar(m) for m in (modelos or ["todos"])))
    if "todos" in pedidos:
        pedidos = list(MODELOS)
    desconocidos = [m for m in pedidos if m not in MODELOS]
    if desconocidos:
        return _error(f"Modelos no disponibles: {desconocidos}.", modelos_disponibles=list(MODELOS))

    resultados, fuentes, advertencias = [], [], []
    for clave in pedidos:
        archivo, nombre = MODELOS[clave]
        nombre_csv = f"metrics_{archivo}{BALANCEOS[balanceo]}.csv"
        ruta = os.path.join(RESULTS_DIR, nombre_csv)
        if not os.path.exists(ruta):
            advertencias.append(f"No hay resultados de {nombre} con {balanceo} (falta {nombre_csv}).")
            continue
        metricas = pd.read_csv(ruta)
        fuentes.append(f"results/{nombre_csv}")
        fila = {
            "modelo": nombre,
            "pliegues": len(metricas),
            "auroc": _media_std(metricas["auroc"]),
            "eod": _media_std(metricas[f"eod_{atributo}"]),
            "disparidad_fpr": _media_std(metricas[f"fpr_disp_{atributo}"]),
            "desviacion_calibracion": _media_std(metricas[f"calib_desv_{atributo}"]),
        }

        # El EOD es una resta: un modelo que casi no detecta a nadie tambien lo tiene
        # bajo. Por eso la TPR mas alta y la mas baja viajan siempre junto al EOD.
        ruta_detalle = os.path.join(RESULTS_DIR, f"detalle_{archivo}.csv")
        if balanceo == "smotenc" and os.path.exists(ruta_detalle):
            grupos = _detalle_por_grupo(archivo, atributo)
            fuentes.append(f"results/detalle_{archivo}.csv")
            for clave, g in [("grupo_mejor_detectado", grupos[0]), ("grupo_peor_detectado", grupos[-1])]:
                fila[clave] = {"grupo": g["grupo"], "tpr": g["tpr"], "tpr_porcentaje": g["tpr_porcentaje"]}
            if por_grupo:
                fila["grupos"] = grupos
        resultados.append(fila)

    if not resultados:
        return _error("No se encontro ningun archivo de resultados para esa consulta.", advertencias=advertencias)

    if balanceo == "class_weight":
        advertencias.append(
            "No se guardo el detalle por grupo con class_weight: no se puede saber que TPR tiene cada grupo, "
            "asi que un EOD bajo aqui podria deberse a que el modelo detecta pocos casos en todos los grupos."
        )
    else:
        advertencias.append(
            "Un EOD bajo no basta para decir que un modelo es justo: puede deberse a que detecta pocos casos en "
            "todos los grupos. Comparar siempre junto con la TPR de los grupos mejor y peor detectados."
        )
    if por_grupo and any(g["muestra_pequena"] for r in resultados for g in r.get("grupos", [])):
        advertencias.append(
            f"Los grupos con muestra_pequena=true tienen menos de {N_MINIMO_POR_PLIEGUE} registros por pliegue: "
            "sus tasas son inestables."
        )

    respuesta = {
        "atributo": atributo,
        "balanceo": balanceo,
        "resultados": resultados,
        "significado_metricas": SIGNIFICADO_METRICAS,
        "advertencias": advertencias,
        "fuentes": fuentes,
    }
    if len(resultados) > 1:
        respuesta["mejor_por_metrica"] = {
            "auroc": max(resultados, key=lambda r: r["auroc"]["media"])["modelo"],
            **{m: min(resultados, key=lambda r: r[m]["media"])["modelo"]
               for m in ("eod", "disparidad_fpr", "desviacion_calibracion")},
        }
    return respuesta


if __name__ == "__main__":
    import json

    print(json.dumps(consultar_equidad("raza", ["todos"], "smotenc", False), indent=2, ensure_ascii=False))
