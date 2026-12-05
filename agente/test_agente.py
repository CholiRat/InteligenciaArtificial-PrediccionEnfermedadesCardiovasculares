"""Pruebas automaticas de la herramienta de equidad y del ciclo de tool calling.

No usan la API de Gemini ni el XGBoost entrenado: el LLM y predecir_riesgo se
sustituyen por dobles, asi que corren en cualquier maquina.

    python -m pytest agente/test_agente.py
"""
import csv
import json
import os
import sys
import types as tipos_python
from types import SimpleNamespace

import pytest

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

import herramienta_equidad as he  # noqa: E402

RESULTS = os.path.join(AQUI, "..", "results")


def consultar(atributo="raza", modelos=("todos",), balanceo="smotenc", por_grupo=False):
    return he.consultar_equidad(atributo, list(modelos), balanceo, por_grupo)


def leer_csv(nombre):
    with open(os.path.join(RESULTS, nombre), encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- herramienta


@pytest.mark.parametrize("balanceo,sufijo", [("smotenc", ""), ("class_weight", "_class_weight")])
@pytest.mark.parametrize("atributo", ["sexo", "raza", "ingreso"])
def test_cifras_coinciden_con_los_csv(atributo, balanceo, sufijo):
    """Recalcula los promedios con el modulo csv, sin pandas, para no repetir el mismo codigo."""
    respuesta = consultar(atributo, balanceo=balanceo)
    assert len(respuesta["resultados"]) == 4
    for (archivo, nombre), fila in zip(he.MODELOS.values(), respuesta["resultados"]):
        assert fila["modelo"] == nombre
        filas = leer_csv(f"metrics_{archivo}{sufijo}.csv")
        for metrica, columna in [("auroc", "auroc"), ("eod", f"eod_{atributo}"),
                                 ("disparidad_fpr", f"fpr_disp_{atributo}"),
                                 ("desviacion_calibracion", f"calib_desv_{atributo}")]:
            esperado = sum(float(f[columna]) for f in filas) / len(filas)
            assert fila[metrica]["media"] == pytest.approx(esperado, abs=1e-4)


def test_detalle_por_grupo():
    fila = consultar(modelos=["random_forest"], por_grupo=True)["resultados"][0]
    assert len(fila["grupos"]) == 8
    assert sum(g["n_total"] for g in fila["grupos"]) == 449_760  # todo el dataset, sin duplicar
    hispana = next(g for g in fila["grupos"] if g["grupo"] == "Hispana")
    filas = [f for f in leer_csv("detalle_random_forest.csv") if f["atributo"] == "raza" and float(f["grupo"]) == 8]
    assert hispana["tpr"] == pytest.approx(sum(float(f["tpr"]) for f in filas) / 5, abs=1e-4)
    assert next(g for g in fila["grupos"] if g["grupo"].startswith("Nativa de Hawai"))["muestra_pequena"]
    assert not hispana["muestra_pequena"]


def test_porcentajes_ya_formateados():
    """El LLM no convierte proporciones: la herramienta entrega el texto del porcentaje."""
    fila = consultar(modelos=["svm_lineal"], por_grupo=True)["resultados"][0]
    peor = fila["grupo_peor_detectado"]
    assert peor["tpr_porcentaje"] == f"{peor['tpr'] * 100:.1f} %"
    assert peor["tpr_porcentaje"] == "2.3 %"  # el caso que fallo con Gemini (TPR 0.0232)
    for g in fila["grupos"]:
        assert g["tpr_porcentaje"].endswith(" %") and g["fpr_porcentaje"].endswith(" %")


def test_el_eod_siempre_va_con_la_tpr():
    for fila in consultar()["resultados"]:
        assert fila["grupo_mejor_detectado"]["tpr"] > fila["grupo_peor_detectado"]["tpr"]


def test_class_weight_declara_que_no_tiene_detalle():
    respuesta = consultar(balanceo="class_weight", por_grupo=True)
    assert all("grupos" not in fila for fila in respuesta["resultados"])
    assert any("detalle por grupo" in a for a in respuesta["advertencias"])


def test_mejor_por_metrica():
    assert consultar()["mejor_por_metrica"]["eod"] == "XGBoost"
    assert "mejor_por_metrica" not in consultar(modelos=["xgboost"])


@pytest.mark.parametrize("cambio", [
    {"atributo": "religion"}, {"modelos": ["red_neuronal"]}, {"balanceo": "adasyn"},
    {"atributo": None}, {"modelos": ["xgboost", "../../secreto"]},
])
def test_entradas_invalidas_dan_error_y_no_cifras(cambio):
    respuesta = consultar(**cambio)
    assert "error" in respuesta and "resultados" not in respuesta


def test_acepta_variantes_de_escritura():
    assert consultar(" Raza ", ["Random Forest"], "Class-Weight")["resultados"][0]["modelo"] == "Random Forest"
    assert he.consultar_equidad("sexo", "xgboost", "smotenc", False)["resultados"][0]["modelo"] == "XGBoost"
    assert len(consultar(modelos=["xgboost", "XGBoost"])["resultados"]) == 1
    assert len(consultar(modelos=[])["resultados"]) == 4


def test_funciona_si_el_llm_omite_argumentos_opcionales():
    """Si Gemini no manda modelos/balanceo/por_grupo pese a la instruccion del
    system prompt, la llamada no debe fallar: deben asumirse sus valores por
    defecto (todos los modelos, smotenc, sin desglose por grupo)."""
    respuesta = he.consultar_equidad(atributo="raza")
    assert "error" not in respuesta
    assert len(respuesta["resultados"]) == 4
    assert respuesta["balanceo"] == "smotenc"
    assert all("grupos" not in fila for fila in respuesta["resultados"])


def test_archivo_faltante_no_rompe(monkeypatch, tmp_path):
    monkeypatch.setattr(he, "RESULTS_DIR", str(tmp_path))
    respuesta = consultar()
    assert "error" in respuesta and len(respuesta["advertencias"]) == 4


def test_respuesta_es_json():
    json.dumps(consultar(por_grupo=True))


# --------------------------------------------------------- ciclo del agente


@pytest.fixture
def agente(monkeypatch):
    falso = tipos_python.ModuleType("herramienta_prediccion")

    def predecir_riesgo(datos_paciente: dict) -> dict:
        """Doble de prueba."""
        if datos_paciente.get("fallar"):
            raise ValueError("fallo simulado")
        return {"probabilidad_riesgo": 0.42}

    falso.predecir_riesgo = predecir_riesgo
    monkeypatch.setitem(sys.modules, "herramienta_prediccion", falso)
    monkeypatch.delitem(sys.modules, "agente", raising=False)
    monkeypatch.delenv("AGENTE_REGISTRO", raising=False)
    import agente as modulo
    yield modulo
    sys.modules.pop("agente", None)


class LLMSimulado:
    """Devuelve respuestas guionadas y guarda lo que el agente le envia."""

    def __init__(self, *guion):
        self.guion, self.enviados = list(guion), []
        self.chats = SimpleNamespace(create=lambda **kw: self)

    def send_message(self, mensaje):
        self.enviados.append(mensaje)
        paso = self.guion.pop(0) if len(self.guion) > 1 else self.guion[0]
        if isinstance(paso, str) or paso is None:
            return SimpleNamespace(function_calls=None, text=paso)
        return SimpleNamespace(function_calls=[SimpleNamespace(name=n, args=a) for n, a in paso], text=None)


EQUIDAD = ("consultar_equidad", {"atributo": "raza", "modelos": ["xgboost"], "balanceo": "smotenc", "por_grupo": False})
PREDICCION = ("predecir_riesgo", {"datos_paciente": {"_SEX": 2}})


def resultados_enviados(mensaje):
    return [(p.function_response.name, p.function_response.response) for p in mensaje]


def test_sin_herramientas(agente):
    assert agente.preguntar("hola", LLMSimulado("respuesta")) == "respuesta"


def test_dos_herramientas_en_el_mismo_turno(agente):
    llm = LLMSimulado([PREDICCION, EQUIDAD], "listo")
    assert agente.preguntar("x", llm) == "listo"
    enviados = resultados_enviados(llm.enviados[1])
    assert [n for n, _ in enviados] == ["predecir_riesgo", "consultar_equidad"]
    assert enviados[1][1]["resultados"][0]["modelo"] == "XGBoost"


def test_herramientas_en_turnos_sucesivos(agente):
    llm = LLMSimulado([PREDICCION], [EQUIDAD], "listo")
    assert agente.preguntar("x", llm) == "listo"
    assert len(llm.enviados) == 3


def test_fallos_se_devuelven_al_llm(agente):
    llm = LLMSimulado([("predecir_riesgo", {"datos_paciente": {"fallar": True}}), ("inventada", {}),
                       ("consultar_equidad", {"atributo": "religion"})], "listo")
    assert agente.preguntar("x", llm) == "listo"
    assert all("error" in r for _, r in resultados_enviados(llm.enviados[1]))


def test_no_entra_en_ciclo_infinito(agente):
    llm = LLMSimulado([EQUIDAD])
    assert "No pude completar" in agente.preguntar("x", llm)
    assert len(llm.enviados) == agente.MAX_RONDAS + 1


def test_registro_apagado_por_defecto_y_opcional(agente, monkeypatch, tmp_path):
    ruta = tmp_path / "registros" / "r.jsonl"
    agente.preguntar("x", LLMSimulado([EQUIDAD], "listo"))
    assert not ruta.exists()
    monkeypatch.setenv("AGENTE_REGISTRO", str(ruta))
    agente.preguntar("pregunta 1", LLMSimulado([EQUIDAD], "listo"))
    agente.preguntar("pregunta 2", LLMSimulado("hola"))
    lineas = [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines()]
    assert [linea["pregunta"] for linea in lineas] == ["pregunta 1", "pregunta 2"]
    assert lineas[0]["invocaciones"][0]["herramienta"] == "consultar_equidad"
    assert lineas[0]["respuesta"] == "listo"


def test_el_sdk_puede_declarar_las_herramientas(agente):
    """El esquema que Gemini recibe sale de la firma y el docstring: si el SDK no lo puede generar, falla al llamar."""
    from google.genai import types

    declaracion = types.FunctionDeclaration.from_callable_with_api_option(
        callable=he.consultar_equidad, api_option="GEMINI_API")
    esquema = declaracion.model_dump(exclude_none=True)
    parametros = esquema.get("parameters_json_schema") or esquema["parameters"]
    assert set(parametros["properties"]) == {"atributo", "modelos", "balanceo", "por_grupo"}
    assert set(parametros["required"]) == {"atributo"}
