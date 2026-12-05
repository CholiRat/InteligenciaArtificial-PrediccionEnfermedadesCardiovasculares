"""Interfaz web del agente de riesgo cardiovascular y equidad (Streamlit).

    cd agente && streamlit run interfaz.py

Requiere GEMINI_API_KEY en el .env de la raiz del repositorio para la pestaña
de chat y los artefactos de entrenar_modelo_final.py para las predicciones.
"""
import html
import os
import sys

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)
if not os.path.isdir("modelo") and os.path.isdir(os.path.join(AQUI, "modelo")):
    os.chdir(AQUI)

load_dotenv(os.path.join(AQUI, "..", ".env"))

from agente import crear_chat, preguntar_con_detalle  # noqa: E402
from herramienta_equidad import GRUPOS, consultar_equidad  # noqa: E402
from herramienta_prediccion import predecir_riesgo  # noqa: E402

# ------------------------------------------------------------------ constantes

st.set_page_config(
    page_title="Heart Studio",
    page_icon=":material/cardiology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NOMBRES_VARIABLES = {
    "_STATE": "Estado de residencia",
    "_SEX": "Sexo",
    "_AGEG5YR": "Grupo de edad (5 años)",
    "_AGE80": "Edad",
    "_RACE": "Raza / etnia",
    "_HISPANC": "Origen hispano",
    "EDUCA": "Nivel educativo",
    "_INCOMG1": "Ingreso familiar anual",
    "MARITAL": "Estado civil",
    "VETERAN3": "Servicio militar (veterano)",
    "EMPLOY1": "Situación laboral",
    "RENTHOM1": "Tenencia de vivienda",
    "PRIMINS2": "Seguro médico principal",
    "MEDCOST1": "Barrera médica por costo",
    "WEIGHT2": "Peso corporal",
    "HEIGHT3": "Estatura",
    "_BMI5": "Índice de masa corporal (IMC)",
    "DIABETE4": "Diabetes",
    "CHCKDNY2": "Enfermedad renal crónica",
    "HAVARTH4": "Artritis",
    "ADDEPEV3": "Depresión",
    "CHCCOPD3": "EPOC / bronquitis crónica",
    "ASTHMA3": "Asma",
    "_SMOKER3": "Historial de tabaquismo",
    "_RFDRHV9": "Consumo elevado de alcohol",
    "_DRNKWK3": "Bebidas alcohólicas por semana",
    "_TOTINDA": "Actividad física reciente",
    "GENHLTH": "Salud general percibida",
    "PHYSHLTH": "Días de mala salud física (último mes)",
    "MENTHLTH": "Días de mala salud mental (último mes)",
}

EJEMPLOS_CHAT = [
    {
        "titulo": "Estimar riesgo clínico",
        "etiqueta": "Predicción + SHAP",
        "texto": (
            "Soy un hombre de 58 años, fumador diario, con un índice de masa "
            "corporal de 31, diabetes y salud general regular. ¿Cuál es mi riesgo "
            "cardiovascular?"
        ),
    },
    {
        "titulo": "Comparar equidad por raza",
        "etiqueta": "4 modelos · BRFSS",
        "texto": (
            "¿Cuál de los cuatro modelos es más parejo entre grupos de raza y qué "
            "cuidado hay que tener al interpretar esa métrica?"
        ),
    },
    {
        "titulo": "Confiabilidad por subgrupo",
        "etiqueta": "XGBoost · Detalle",
        "texto": (
            "¿Qué tan confiable es la predicción de XGBoost para una mujer hispana?"
        ),
    },
    {
        "titulo": "SMOTENC vs. class weight",
        "etiqueta": "Balanceo · Ingreso",
        "texto": (
            "¿Cómo cambia la equidad por nivel de ingreso entre SMOTENC y class_weight?"
        ),
    },
]

ETIQUETAS_ATRIBUTO = {"sexo": "Sexo", "raza": "Raza / etnia", "ingreso": "Ingreso anual"}
ETIQUETAS_BALANCEO = {"smotenc": "SMOTENC", "class_weight": "Class Weight"}

OPCION_OMITIR = "No especificar (imputar)"

OPCIONES_SEXO = {OPCION_OMITIR: None, "Hombre": 1, "Mujer": 2}
OPCIONES_RAZA = {OPCION_OMITIR: None, **{v: k for k, v in GRUPOS["raza"].items()}}
OPCIONES_INGRESO = {OPCION_OMITIR: None, **{v: k for k, v in GRUPOS["ingreso"].items()}}
OPCIONES_GENHLTH = {
    OPCION_OMITIR: None,
    "Excelente": 1,
    "Muy buena": 2,
    "Buena": 3,
    "Regular": 4,
    "Mala": 5,
}
OPCIONES_FUMADOR = {
    OPCION_OMITIR: None,
    "Fumador diario": 1,
    "Fumador algunos días": 2,
    "Exfumador": 3,
    "Nunca fumó": 4,
}
OPCIONES_DIABETES = {
    OPCION_OMITIR: None,
    "Sí": 1,
    "Solo durante embarazo": 2,
    "No": 3,
    "Prediabetes": 4,
}
OPCIONES_SI_NO = {OPCION_OMITIR: None, "Sí": 1, "No": 2}
OPCIONES_ALCOHOL = {OPCION_OMITIR: None, "No": 1, "Sí (consumo elevado)": 2}
OPCIONES_EDUCA = {
    OPCION_OMITIR: None,
    "Nunca asistió / kínder": 1,
    "Primaria": 2,
    "Secundaria incompleta": 3,
    "Secundaria completa": 4,
    "Universidad / técnico incompleto": 5,
    "Universitario graduado": 6,
}
OPCIONES_EMPLEO = {
    OPCION_OMITIR: None,
    "Empleado": 1,
    "Trabajador independiente": 2,
    "Desempleado (≥ 1 año)": 3,
    "Desempleado (< 1 año)": 4,
    "Ama/o de casa": 5,
    "Estudiante": 6,
    "Jubilado/a": 7,
    "Incapacitado para trabajar": 8,
}
OPCIONES_MARITAL = {
    OPCION_OMITIR: None,
    "Casado/a": 1,
    "Divorciado/a": 2,
    "Viudo/a": 3,
    "Separado/a": 4,
    "Nunca casado/a": 5,
    "Pareja de hecho": 6,
}
OPCIONES_VIVIENDA = {OPCION_OMITIR: None, "Propia": 1, "Alquilada": 2, "Otro": 3}

# ------------------------------------------------------------------ estilos

ESTILOS_CSS = """
<style>
/* Espaciado general limpio */
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
}

/* Barra lateral refinada */
section[data-testid="stSidebar"] {
    border-right: 1px solid #E5E9F0;
}
.sidebar-brand {
    padding: 0.25rem 0 0.75rem 0;
    border-bottom: 1px solid #ECEFF4;
    margin-bottom: 0.9rem;
}
.sidebar-brand-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #1B2432;
    letter-spacing: -0.01em;
    margin: 0;
}
.sidebar-brand-sub {
    font-size: 0.8rem;
    color: #5B677A;
    margin: 0.2rem 0 0 0;
}
.sidebar-disclaimer {
    background: #FBF6F6;
    border: 1px solid #F0D9DC;
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
    font-size: 0.78rem;
    line-height: 1.45;
    color: #6E333B;
    margin-top: 0.75rem;
}

/* Encabezado de seccion */
.page-header {
    background: #FFFFFF;
    border: 1px solid #E5E9F0;
    border-top: 3px solid #B83B4A;
    border-radius: 10px;
    padding: 1.1rem 1.35rem;
    margin-bottom: 1.15rem;
}
.page-header h1 {
    font-size: 1.45rem;
    font-weight: 700;
    color: #1B2432;
    margin: 0 0 0.25rem 0;
    letter-spacing: -0.015em;
}
.page-header p {
    font-size: 0.92rem;
    color: #526074;
    margin: 0;
    line-height: 1.5;
}
.pill-tag {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #8F2C38;
    background: #FBECEF;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}

/* Tarjeta de riesgo y SHAP */
.risk-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-top: 0.65rem;
    margin-bottom: 0.5rem;
}
.risk-card-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.risk-pct {
    font-size: 1.85rem;
    font-weight: 700;
    color: #1B2432;
    line-height: 1;
}
.risk-label {
    font-size: 0.8rem;
    color: #5B677A;
    margin-left: 0.45rem;
}
.risk-badge {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
}
.badge-bajo { background: #E6F4F1; color: #19695C; }
.badge-moderado { background: #FEF3DC; color: #9A5B0B; }
.badge-elevado { background: #FCE8EB; color: #9E2636; }

.risk-bar-wrap {
    position: relative;
    height: 10px;
    background: #EDF1F7;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.45rem 0 0.25rem 0;
}
.risk-bar-fill {
    height: 100%;
    border-radius: 999px;
}
.risk-bar-threshold {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #475569;
    opacity: 0.55;
}
.risk-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.76rem;
    color: #64748B;
    margin-bottom: 0.85rem;
}

.shap-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: #334155;
    margin: 0.2rem 0 0.5rem 0;
}
.shap-row {
    display: grid;
    grid-template-columns: minmax(120px, 1.35fr) 1.6fr 62px;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.38rem;
    font-size: 0.81rem;
}
.shap-name {
    color: #1E293B;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.shap-track {
    background: #F1F5F9;
    height: 8px;
    border-radius: 4px;
    overflow: hidden;
}
.shap-bar-pos { background: #C23B4E; height: 100%; border-radius: 4px; }
.shap-bar-neg { background: #2A7F8E; height: 100%; border-radius: 4px; }
.shap-val {
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    font-size: 0.77rem;
}
.shap-val-pos { color: #A62B3C; }
.shap-val-neg { color: #1E6B78; }
.shap-legend {
    display: flex;
    gap: 1rem;
    font-size: 0.73rem;
    color: #64748B;
    margin-top: 0.55rem;
}
.dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 4px;
}

/* Estado vacio del chat */
.welcome-box {
    background: #FFFFFF;
    border: 1px solid #E5E9F0;
    border-radius: 10px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
}
.welcome-box h3 {
    font-size: 1.05rem;
    font-weight: 600;
    color: #1B2432;
    margin: 0 0 0.35rem 0;
}
.welcome-box p {
    font-size: 0.89rem;
    color: #526074;
    margin: 0;
    line-height: 1.5;
}
.example-meta {
    font-size: 0.72rem;
    font-weight: 600;
    color: #8F2C38;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 0.2rem;
}
.example-text {
    font-size: 0.85rem;
    color: #334155;
    line-height: 1.45;
    margin-bottom: 0.6rem;
}

/* Tablas limpias sin barra interactiva de ocultar columnas */
.clean-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid #E5E9F0;
    border-radius: 8px;
    background: #FFFFFF;
    margin-top: 0.35rem;
    margin-bottom: 0.45rem;
}
.clean-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    color: #1B2432;
}
.clean-table thead th {
    background: #F8FAFC;
    color: #475569;
    font-weight: 600;
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    padding: 0.62rem 0.75rem;
    border-bottom: 1px solid #E2E8F0;
    text-align: left;
    white-space: nowrap;
}
.clean-table tbody td {
    padding: 0.58rem 0.75rem;
    border-bottom: 1px solid #F1F5F9;
    vertical-align: middle;
}
.clean-table tbody tr:last-child td {
    border-bottom: none;
}
.clean-table tbody tr:hover {
    background: #F8FAFC;
}
.clean-table .col-num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.clean-table .col-strong {
    font-weight: 600;
    color: #1B2432;
}
.mini-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    white-space: nowrap;
}
.mini-pill-warn { background: #FEF3DC; color: #9A5B0B; }
.mini-pill-ok { background: #E6F4F1; color: #19695C; }
</style>
"""

st.markdown(ESTILOS_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ utilidades


def _edad_a_grupo_5y(edad: int) -> int:
    if edad < 25:
        return 1
    if edad >= 80:
        return 13
    return int((edad - 25) // 5) + 2


def _nombre_variable(col: str) -> str:
    return NOMBRES_VARIABLES.get(col, col)


def _nivel_riesgo(prob: float) -> tuple[str, str, str]:
    if prob >= 0.50:
        return "Riesgo elevado (≥ 50%)", "badge-elevado", "#C23B4E"
    if prob >= 0.30:
        return "Riesgo moderado (30–49%)", "badge-moderado", "#D9822B"
    return "Riesgo bajo (< 30%)", "badge-bajo", "#2A7F8E"


def _nota_centrada(texto: str) -> None:
    """Nota aclaratoria justificada, con el mismo estilo visual de st.caption."""
    st.markdown(
        f'<p style="text-align:justify;color:#64748B;font-size:0.82rem;'
        f'line-height:1.45;margin:0.4rem 0;">{html.escape(texto)}</p>',
        unsafe_allow_html=True,
    )


def render_tarjeta_prediccion(resultado: dict) -> None:
    """Muestra la probabilidad estimada, completitud de datos y factores SHAP."""
    prob = float(resultado.get("probabilidad_riesgo", 0.0))
    pct = prob * 100.0
    etiqueta_nivel, clase_badge, color_barra = _nivel_riesgo(prob)
    proporcionados = int(resultado.get("campos_proporcionados", 0))
    imputados = int(resultado.get("campos_imputados", 0))
    total = proporcionados + imputados
    descartados = resultado.get("campos_descartados_por_invalidos") or []
    factores = resultado.get("principales_factores") or []

    max_abs = max((abs(float(f["impacto_shap"])) for f in factores), default=1.0) or 1.0
    filas_shap = []
    for f in factores:
        nombre = html.escape(_nombre_variable(f["variable"]))
        val = float(f["impacto_shap"])
        ancho = min(100.0, max(6.0, abs(val) / max_abs * 100.0))
        es_pos = val >= 0
        clase_barra = "shap-bar-pos" if es_pos else "shap-bar-neg"
        clase_val = "shap-val-pos" if es_pos else "shap-val-neg"
        signo = "+" if es_pos else ""
        filas_shap.append(
            f'<div class="shap-row">'
            f'<span class="shap-name" title="{nombre}">{nombre}</span>'
            f'<div class="shap-track"><div class="{clase_barra}" style="width:{ancho:.1f}%"></div></div>'
            f'<span class="shap-val {clase_val}">{signo}{val:.3f}</span>'
            f"</div>"
        )

    bloque_html = (
        f'<div class="risk-card">'
        f'  <div class="risk-card-top">'
        f'    <div>'
        f'      <span class="risk-pct">{pct:.1f}%</span>'
        f'      <span class="risk-label">probabilidad estimada (XGBoost)</span>'
        f"    </div>"
        f'    <span class="risk-badge {clase_badge}">{html.escape(etiqueta_nivel)}</span>'
        f"  </div>"
        f'  <div class="risk-bar-wrap">'
        f'    <div class="risk-bar-fill" style="width:{min(100.0, max(1.0, pct)):.1f}%; background:{color_barra};"></div>'
        f'    <div class="risk-bar-threshold" title="Umbral de clasificación: 50%"></div>'
        f"  </div>"
        f'  <div class="risk-meta">'
        f"    <span>Datos reales: <strong>{proporcionados}/{total}</strong> ({imputados} imputados)</span>"
        f"    <span>Umbral de clasificación: 50%</span>"
        f"  </div>"
        f'  <div class="shap-title">Principales factores que influyeron en este resultado (SHAP)</div>'
        f'  {"".join(filas_shap)}'
        f'  <div class="shap-legend">'
        f'    <span><span class="dot" style="background:#C23B4E;"></span>Aumenta el riesgo estimado</span>'
        f'    <span><span class="dot" style="background:#2A7F8E;"></span>Reduce el riesgo estimado</span>'
        f"  </div>"
        f"</div>"
    )
    st.markdown(bloque_html, unsafe_allow_html=True)

    if proporcionados <= 5:
        _nota_centrada(
            "Nota: se proporcionaron pocos datos reales; el resto se completó por "
            "imputación estadística, por lo que la estimación tiene mayor incertidumbre."
        )
    elif imputados > 0:
        _nota_centrada(
            f"Nota: {imputados} de los 30 campos se completaron por imputación estadística "
            "(muestreo aleatorio de la distribución real del estudio), por lo que volver a "
            "calcular este mismo perfil puede dar un resultado ligeramente distinto cada vez. "
            "Con más datos reales, la estimación es más estable."
        )
    if descartados:
        nombres_desc = ", ".join(_nombre_variable(c) for c in descartados)
        st.warning(f"Valores descartados por formato o rango inválido: {nombres_desc}.")


def render_tabla_modelos_html(resultados: list[dict]) -> None:
    """Renderiza el resumen numérico por modelo como tabla HTML limpia."""
    tiene_grupos = any("grupo_mejor_detectado" in r for r in resultados)
    headers = [
        ("Modelo", False),
        ("AUROC", True),
        ("EOD", True),
        ("Disp. FPR", True),
        ("Desv. calib.", True),
    ]
    if tiene_grupos:
        headers.extend([("Mejor grupo (TPR)", False), ("Peor grupo (TPR)", False)])

    ths = "".join(
        f'<th class="{"col-num" if es_num else ""}">{html.escape(titulo)}</th>'
        for titulo, es_num in headers
    )
    filas_html = []
    for r in resultados:
        celdas = [
            f'<td class="col-strong">{html.escape(r["modelo"])}</td>',
            f'<td class="col-num">{r["auroc"]["media"]:.4f}</td>',
            f'<td class="col-num">{r["eod"]["media"]:.4f}</td>',
            f'<td class="col-num">{r["disparidad_fpr"]["media"]:.4f}</td>',
            f'<td class="col-num">{r["desviacion_calibracion"]["media"]:.4f}</td>',
        ]
        if tiene_grupos:
            mejor = r.get("grupo_mejor_detectado")
            peor = r.get("grupo_peor_detectado")
            txt_mejor = f"{mejor['grupo']} ({mejor['tpr_porcentaje']})" if mejor else "—"
            txt_peor = f"{peor['grupo']} ({peor['tpr_porcentaje']})" if peor else "—"
            celdas.append(f"<td>{html.escape(txt_mejor)}</td>")
            celdas.append(f"<td>{html.escape(txt_peor)}</td>")
        filas_html.append(f"<tr>{''.join(celdas)}</tr>")

    st.markdown(
        '<div class="clean-table-wrap"><table class="clean-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(filas_html)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )


def render_tabla_grupos_html(grupos: list[dict]) -> None:
    """Renderiza el desglose por grupo demográfico como tabla HTML limpia."""
    headers = [
        ("Grupo", False),
        ("Registros", True),
        ("TPR", True),
        ("FPR", True),
        ("Calibración", True),
        ("Estabilidad", False),
    ]
    ths = "".join(
        f'<th class="{"col-num" if es_num else ""}">{html.escape(titulo)}</th>'
        for titulo, es_num in headers
    )
    filas_html = []
    for g in grupos:
        pill = (
            '<span class="mini-pill mini-pill-warn">Muestra pequeña</span>'
            if g.get("muestra_pequena")
            else '<span class="mini-pill mini-pill-ok">Adecuada</span>'
        )
        celdas = [
            f'<td class="col-strong">{html.escape(str(g["grupo"]))}</td>',
            f'<td class="col-num">{int(g["n_total"]):,}</td>',
            f'<td class="col-num">{html.escape(str(g["tpr_porcentaje"]))}</td>',
            f'<td class="col-num">{html.escape(str(g["fpr_porcentaje"]))}</td>',
            f'<td class="col-num">{float(g["calibracion"]):.3f}</td>',
            f"<td>{pill}</td>",
        ]
        filas_html.append(f"<tr>{''.join(celdas)}</tr>")

    st.markdown(
        '<div class="clean-table-wrap"><table class="clean-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(filas_html)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )


def render_evidencia_herramientas(invocaciones: list[dict]) -> None:
    """Muestra tarjetas visuales para predicciones y un detalle técnico plegable."""
    if not invocaciones:
        return

    for inv in invocaciones:
        res = inv.get("resultado") or {}
        if inv.get("herramienta") == "predecir_riesgo" and "probabilidad_riesgo" in res:
            render_tarjeta_prediccion(res)

    n = len(invocaciones)
    etiqueta = (
        f"Evidencia técnica ({n} consulta)" if n == 1 else f"Evidencia técnica ({n} consultas)"
    )
    with st.expander(etiqueta, expanded=False):
        for idx, inv in enumerate(invocaciones, start=1):
            nombre = inv.get("herramienta", "herramienta")
            segs = inv.get("segundos", 0.0)
            res = inv.get("resultado") or {}
            st.markdown(f"**{idx}. `{nombre}`** · `{segs:.2f} s`")

            if nombre == "consultar_equidad" and "resultados" in res:
                atr = ETIQUETAS_ATRIBUTO.get(res.get("atributo"), res.get("atributo"))
                bal = ETIQUETAS_BALANCEO.get(res.get("balanceo"), res.get("balanceo"))
                st.caption(f"Atributo: {atr} · Balanceo: {bal}")
                render_tabla_modelos_html(res["resultados"])

                for r in res["resultados"]:
                    if r.get("grupos"):
                        st.caption(f"Desglose por grupo — {r['modelo']}")
                        render_tabla_grupos_html(r["grupos"])

                if res.get("fuentes"):
                    st.caption("Fuentes: " + ", ".join(f"`{f}`" for f in res["fuentes"]))
            elif nombre == "predecir_riesgo":
                datos_enviados = (inv.get("argumentos") or {}).get("datos_paciente") or {}
                if datos_enviados:
                    traducidos = {
                        _nombre_variable(k): v for k, v in datos_enviados.items()
                    }
                    st.caption("Campos extraídos de la consulta:")
                    st.json(traducidos)
            else:
                st.json(res)

            if idx < n:
                st.divider()


@st.cache_data(show_spinner=False)
def _cargar_equidad(atributo: str, balanceo: str) -> dict:
    return consultar_equidad(
        atributo=atributo,
        modelos=["todos"],
        balanceo=balanceo,
        por_grupo=(balanceo == "smotenc"),
    )


DEFAULTS_EVALUACION = {
    "ev_usar_edad": True,
    "ev_edad": 50,
    "ev_sexo": OPCION_OMITIR,
    "ev_raza": OPCION_OMITIR,
    "ev_genhlth": OPCION_OMITIR,
    "ev_usar_antro": True,
    "ev_peso": 76.0,
    "ev_estatura": 170.0,
    "ev_fumador": OPCION_OMITIR,
    "ev_actividad": OPCION_OMITIR,
    "ev_alcohol": OPCION_OMITIR,
    "ev_diabetes": OPCION_OMITIR,
    "ev_renal": OPCION_OMITIR,
    "ev_artritis": OPCION_OMITIR,
    "ev_depresion": OPCION_OMITIR,
    "ev_epoc": OPCION_OMITIR,
    "ev_asma": OPCION_OMITIR,
    "ev_usar_dias": False,
    "ev_phys": 0,
    "ev_ment": 0,
    "ev_ingreso": OPCION_OMITIR,
    "ev_educa": OPCION_OMITIR,
    "ev_empleo": OPCION_OMITIR,
    "ev_marital": OPCION_OMITIR,
    "ev_vivienda": OPCION_OMITIR,
    "ev_medcost": OPCION_OMITIR,
    "ev_veteran": OPCION_OMITIR,
}


def _inicializar_estado() -> None:
    st.session_state.setdefault("nav_vista", "Asistente conversacional")
    st.session_state.setdefault("mensajes", [])
    st.session_state.setdefault("pregunta_pendiente", None)
    st.session_state.setdefault("eval_resultado", None)
    st.session_state.setdefault("eval_resumen", "")
    for clave, valor in DEFAULTS_EVALUACION.items():
        st.session_state.setdefault(clave, valor)
    destino = st.session_state.pop("vista_destino", None)
    if destino:
        st.session_state.nav_vista = destino


def _asegurar_chat():
    chat = st.session_state.get("chat")
    if chat is None or not hasattr(chat, "_cliente_ref"):
        st.session_state.chat = crear_chat()


def _reiniciar_chat() -> None:
    if os.environ.get("GEMINI_API_KEY"):
        st.session_state.chat = crear_chat()
    else:
        st.session_state.pop("chat", None)
    st.session_state.mensajes = []
    st.session_state.pregunta_pendiente = None


def _encolar_pregunta(texto: str) -> None:
    st.session_state.vista_destino = "Asistente conversacional"
    st.session_state.pregunta_pendiente = texto


# ------------------------------------------------------------------ vistas


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<p class="sidebar-brand-title">Heart Studio · BRFSS 2024</p>'
            '<p class="sidebar-brand-sub">Predicción cardiovascular y auditoría de equidad</p>'
            "</div>",
            unsafe_allow_html=True,
        )

        vistas = [
            "Asistente conversacional",
            "Evaluación directa",
            "Equidad entre modelos",
        ]
        vista = st.radio(
            "Sección",
            vistas,
            key="nav_vista",
            label_visibility="collapsed",
        )

        st.divider()

        if vista == "Asistente conversacional":
            turnos = sum(1 for m in st.session_state.mensajes if m["rol"] == "user")
            herramientas = sum(
                len(m.get("invocaciones") or [])
                for m in st.session_state.mensajes
                if m["rol"] == "assistant"
            )
            c1, c2 = st.columns(2)
            c1.metric("Consultas", turnos)
            c2.metric("Herramientas", herramientas)

            if st.button(
                "Nueva conversación",
                icon=":material/refresh:",
                width="stretch",
            ):
                _reiniciar_chat()
                st.rerun()

            if st.session_state.mensajes:
                with st.expander("Preguntas sugeridas", expanded=False):
                    for idx, ej in enumerate(EJEMPLOS_CHAT):
                        if st.button(
                            ej["titulo"],
                            key=f"sb_ej_{idx}",
                            width="stretch",
                        ):
                            _encolar_pregunta(ej["texto"])
                            st.rerun()

        with st.expander("Acerca del estudio", expanded=False):
            st.markdown(
                "- **Dataset:** BRFSS 2024 (CDC, ~450 mil registros)\n"
                "- **Modelo en vivo:** XGBoost + SMOTENC con explicación local SHAP\n"
                "- **Modelos comparados:** Regresión Logística, SVM lineal, Random Forest y XGBoost (CV de 5 pliegues)\n"
                "- **Atributos protegidos:** sexo, raza/etnia e ingreso anual"
            )

        st.markdown(
            '<div class="sidebar-disclaimer">'
            "<strong>Aviso:</strong> las estimaciones son estadísticas y tienen fines "
            "académicos. No constituyen un diagnóstico ni reemplazan una consulta médica."
            "</div>",
            unsafe_allow_html=True,
        )

    return vista


def _procesar_pregunta_chat(pregunta: str) -> None:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(pregunta)

    with st.chat_message("assistant", avatar=":material/cardiology:"):
        with st.status("Analizando consulta y ejecutando herramientas...", expanded=False) as estado:
            try:
                respuesta, invocaciones = preguntar_con_detalle(
                    pregunta, chat=st.session_state.chat
                )
                if invocaciones:
                    nombres = ", ".join(
                        dict.fromkeys(inv["herramienta"] for inv in invocaciones)
                    )
                    estado.update(
                        label=f"Respuesta lista · herramientas usadas: {nombres}",
                        state="complete",
                    )
                else:
                    estado.update(label="Respuesta lista", state="complete")
            except Exception as e:
                respuesta = f"Ocurrió un error al responder: `{type(e).__name__}`: {e}"
                invocaciones = []
                estado.update(label="Error al consultar el agente", state="error")

        st.markdown(respuesta)
        render_evidencia_herramientas(invocaciones)

    st.session_state.mensajes.append(
        {"rol": "assistant", "texto": respuesta, "invocaciones": invocaciones}
    )


def render_vista_chat() -> None:
    st.markdown(
        '<div class="page-header">'
        '<span class="pill-tag">Agente conversacional · Gemini + XGBoost + SHAP</span>'
        "<h1>Asistente de riesgo cardiovascular y equidad</h1>"
        "<p>Describe un perfil en lenguaje natural para estimar el riesgo y sus factores "
        "principales, o consulta qué tan parejos son los 4 modelos del estudio por sexo, "
        "raza e ingreso.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if not os.environ.get("GEMINI_API_KEY"):
        st.error(
            "No se encontró `GEMINI_API_KEY`. Crea un archivo `.env` en la raíz del "
            "repositorio con `GEMINI_API_KEY=<tu llave>` y reinicia la aplicación. "
            "Mientras tanto, puedes usar las secciones **Evaluación directa** y "
            "**Equidad entre modelos** desde la barra lateral."
        )
        return

    _asegurar_chat()

    if not st.session_state.mensajes and not st.session_state.pregunta_pendiente:
        st.markdown(
            '<div class="welcome-box">'
            "<h3>¿Por dónde quieres empezar?</h3>"
            "<p>Puedes escribir cualquier pregunta abajo o probar uno de estos ejemplos "
            "para ver el modelo predictivo y la auditoría de equidad en acción.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(2, gap="medium")
        for idx, ej in enumerate(EJEMPLOS_CHAT):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="example-meta">{html.escape(ej["etiqueta"])}</div>'
                        f'<div class="example-text">{html.escape(ej["texto"])}</div>',
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        ej["titulo"],
                        key=f"inicio_ej_{idx}",
                        icon=":material/arrow_forward:",
                        width="stretch",
                    ):
                        st.session_state.pregunta_pendiente = ej["texto"]
                        st.rerun()

    for mensaje in st.session_state.mensajes:
        avatar = ":material/person:" if mensaje["rol"] == "user" else ":material/cardiology:"
        with st.chat_message(mensaje["rol"], avatar=avatar):
            st.markdown(mensaje["texto"])
            if mensaje["rol"] == "assistant":
                render_evidencia_herramientas(mensaje.get("invocaciones") or [])

    pregunta_escrita = st.chat_input(
        "Escribe un caso clínico o pregunta sobre equidad de los modelos..."
    )
    pregunta_a_enviar = pregunta_escrita or st.session_state.pregunta_pendiente
    if st.session_state.pregunta_pendiente:
        st.session_state.pregunta_pendiente = None

    if pregunta_a_enviar:
        _procesar_pregunta_chat(pregunta_a_enviar)
        # Vuelve a correr el script para que la barra lateral (Consultas,
        # Herramientas), que se dibuja antes de procesar la pregunta, refleje
        # los mensajes recien agregados en vez de quedar un turno atras.
        st.rerun()


def _aplicar_preset(preset: str) -> None:
    if preset == "alto":
        valores = {
            "ev_usar_edad": True,
            "ev_edad": 64,
            "ev_sexo": "Hombre",
            "ev_raza": "Blanca no hispana",
            "ev_genhlth": "Regular",
            "ev_usar_antro": True,
            "ev_peso": 96.0,
            "ev_estatura": 174.0,
            "ev_fumador": "Fumador diario",
            "ev_actividad": "No",
            "ev_alcohol": "No",
            "ev_diabetes": "Sí",
            "ev_renal": "No",
            "ev_artritis": "Sí",
            "ev_depresion": "No",
            "ev_epoc": "No",
            "ev_asma": "No",
            "ev_usar_dias": True,
            "ev_phys": 10,
            "ev_ment": 4,
            "ev_ingreso": "$25,000 a $34,999",
            "ev_educa": "Secundaria completa",
            "ev_empleo": "Jubilado/a",
            "ev_marital": "Casado/a",
            "ev_vivienda": "Propia",
            "ev_medcost": "No",
            "ev_veteran": "No",
        }
    else:
        valores = {
            "ev_usar_edad": True,
            "ev_edad": 32,
            "ev_sexo": "Mujer",
            "ev_raza": "Hispana",
            "ev_genhlth": "Muy buena",
            "ev_usar_antro": True,
            "ev_peso": 61.0,
            "ev_estatura": 165.0,
            "ev_fumador": "Nunca fumó",
            "ev_actividad": "Sí",
            "ev_alcohol": "No",
            "ev_diabetes": "No",
            "ev_renal": "No",
            "ev_artritis": "No",
            "ev_depresion": "No",
            "ev_epoc": "No",
            "ev_asma": "No",
            "ev_usar_dias": True,
            "ev_phys": 0,
            "ev_ment": 2,
            "ev_ingreso": "$50,000 a $99,999",
            "ev_educa": "Universitario graduado",
            "ev_empleo": "Empleado",
            "ev_marital": "Casado/a",
            "ev_vivienda": "Propia",
            "ev_medcost": "No",
            "ev_veteran": "No",
        }
    for k, v in valores.items():
        st.session_state[k] = v


_ETIQUETAS_SEXO = {1: "hombre", 2: "mujer"}


def _construir_resumen_natural(resultado: dict, datos: dict) -> str:
    """Describe el resultado YA calculado (no el perfil crudo), para que el
    asistente lo explique sin volver a invocar predecir_riesgo: esa herramienta
    imputa al azar los campos faltantes, así que una segunda llamada con el
    mismo perfil puede dar una probabilidad distinta."""
    pct = float(resultado.get("probabilidad_riesgo", 0.0)) * 100.0
    proporcionados = int(resultado.get("campos_proporcionados", 0))
    imputados = int(resultado.get("campos_imputados", 0))
    factores = resultado.get("principales_factores") or []
    factores_txt = "; ".join(
        f"{_nombre_variable(f['variable'])} ({float(f['impacto_shap']):+.3f})" for f in factores
    )

    grupo_bits = []
    if datos.get("_SEX") in _ETIQUETAS_SEXO:
        grupo_bits.append(_ETIQUETAS_SEXO[datos["_SEX"]])
    if datos.get("_RACE") in GRUPOS["raza"]:
        grupo_bits.append(GRUPOS["raza"][datos["_RACE"]].lower())
    if datos.get("_INCOMG1") in GRUPOS["ingreso"]:
        grupo_bits.append(f"ingreso {GRUPOS['ingreso'][datos['_INCOMG1']]}")
    grupo_txt = f" (grupo: {', '.join(grupo_bits)})" if grupo_bits else ""

    return (
        f"Ya se calculó el riesgo cardiovascular de este perfil con el modelo XGBoost: "
        f"probabilidad estimada {pct:.1f}% ({proporcionados} campos reales de 30, {imputados} "
        f"imputados). Factores principales según SHAP: {factores_txt}. No vuelvas a estimar el "
        f"riesgo ni llames a predecir_riesgo: explica este resultado ya calculado en lenguaje "
        f"sencillo para la persona{grupo_txt}. Si es relevante, usa consultar_equidad para "
        f"indicar qué tan confiable es esta predicción para su grupo demográfico."
    )


def render_vista_evaluacion() -> None:
    st.markdown(
        '<div class="page-header">'
        '<span class="pill-tag">Modelo predictivo · XGBoost + SMOTENC</span>'
        "<h1>Evaluación directa de riesgo cardiovascular</h1>"
        "<p>Ingresa los datos disponibles de un perfil para calcular su probabilidad "
        "estimada y los 5 factores SHAP más influyentes. No es necesario completar todos "
        "los campos: los que dejes sin especificar se imputan automáticamente desde la "
        "distribución de BRFSS 2024.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    p1, p2, p3 = st.columns([1.15, 1.15, 2.7])
    with p1:
        if st.button("Ejemplo: perfil de riesgo alto", width="stretch"):
            _aplicar_preset("alto")
            st.session_state.auto_calcular = True
            st.rerun()
    with p2:
        if st.button("Ejemplo: perfil de riesgo bajo", width="stretch"):
            _aplicar_preset("bajo")
            st.session_state.auto_calcular = True
            st.rerun()

    col_form, col_res = st.columns([1.45, 1.0], gap="large")

    with col_form:
        with st.container(border=True):
            st.subheader("1. Perfil básico y salud general")
            c1, c2 = st.columns(2)
            usar_edad = c1.checkbox("Especificar edad", key="ev_usar_edad")
            edad = c1.slider(
                "Edad (años)",
                min_value=18,
                max_value=80,
                disabled=not usar_edad,
                key="ev_edad",
            )
            sexo = c2.selectbox("Sexo", list(OPCIONES_SEXO), key="ev_sexo")
            raza = c1.selectbox("Raza / etnia", list(OPCIONES_RAZA), key="ev_raza")
            genhlth = c2.selectbox(
                "Salud general percibida", list(OPCIONES_GENHLTH), key="ev_genhlth"
            )

        with st.container(border=True):
            st.subheader("2. Antropometría y hábitos")
            usar_antro = st.checkbox(
                "Especificar peso y estatura (calcula IMC)",
                key="ev_usar_antro",
            )
            a1, a2, a3 = st.columns(3)
            peso = a1.number_input(
                "Peso (kg)",
                min_value=30.0,
                max_value=250.0,
                step=0.5,
                disabled=not usar_antro,
                key="ev_peso",
            )
            estatura = a2.number_input(
                "Estatura (cm)",
                min_value=120.0,
                max_value=225.0,
                step=1.0,
                disabled=not usar_antro,
                key="ev_estatura",
            )
            imc_calc = peso / ((estatura / 100.0) ** 2) if usar_antro else None
            a3.metric("IMC calculado", f"{imc_calc:.1f}" if imc_calc else "Imputado")

            h1, h2, h3 = st.columns(3)
            fumador = h1.selectbox(
                "Tabaquismo", list(OPCIONES_FUMADOR), key="ev_fumador"
            )
            actividad = h2.selectbox(
                "Actividad física (30 días)", list(OPCIONES_SI_NO), key="ev_actividad"
            )
            alcohol = h3.selectbox(
                "Consumo elevado de alcohol", list(OPCIONES_ALCOHOL), key="ev_alcohol"
            )

        with st.expander("3. Condiciones médicas y salud del último mes", expanded=False):
            m1, m2, m3 = st.columns(3)
            diabetes = m1.selectbox("Diabetes", list(OPCIONES_DIABETES), key="ev_diabetes")
            renal = m2.selectbox("Enfermedad renal", list(OPCIONES_SI_NO), key="ev_renal")
            artritis = m3.selectbox("Artritis", list(OPCIONES_SI_NO), key="ev_artritis")
            depresion = m1.selectbox("Depresión", list(OPCIONES_SI_NO), key="ev_depresion")
            epoc = m2.selectbox("EPOC / bronquitis", list(OPCIONES_SI_NO), key="ev_epoc")
            asma = m3.selectbox("Asma", list(OPCIONES_SI_NO), key="ev_asma")

            usar_dias = st.checkbox(
                "Especificar días de mala salud en el último mes",
                key="ev_usar_dias",
            )
            d1, d2 = st.columns(2)
            phys = d1.slider(
                "Días de mala salud física (0–30)",
                0,
                30,
                disabled=not usar_dias,
                key="ev_phys",
            )
            ment = d2.slider(
                "Días de mala salud mental (0–30)",
                0,
                30,
                disabled=not usar_dias,
                key="ev_ment",
            )

        with st.expander("4. Contexto socioeconómico (opcional)", expanded=False):
            s1, s2 = st.columns(2)
            ingreso = s1.selectbox(
                "Ingreso familiar anual", list(OPCIONES_INGRESO), key="ev_ingreso"
            )
            educa = s2.selectbox("Nivel educativo", list(OPCIONES_EDUCA), key="ev_educa")
            empleo = s1.selectbox("Situación laboral", list(OPCIONES_EMPLEO), key="ev_empleo")
            marital = s2.selectbox("Estado civil", list(OPCIONES_MARITAL), key="ev_marital")
            vivienda = s1.selectbox("Vivienda", list(OPCIONES_VIVIENDA), key="ev_vivienda")
            medcost = s2.selectbox(
                "No pudo ir al médico por costo", list(OPCIONES_SI_NO), key="ev_medcost"
            )
            veteran = s1.selectbox("Veterano militar", list(OPCIONES_SI_NO), key="ev_veteran")

        calcular = st.button(
            "Calcular riesgo estimado",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        )

        if calcular or st.session_state.pop("auto_calcular", False):
            datos: dict = {}

            if usar_edad:
                datos["_AGE80"] = edad
                datos["_AGEG5YR"] = _edad_a_grupo_5y(edad)
            if OPCIONES_SEXO[sexo] is not None:
                datos["_SEX"] = OPCIONES_SEXO[sexo]
            if OPCIONES_RAZA[raza] is not None:
                cod_raza = OPCIONES_RAZA[raza]
                datos["_RACE"] = cod_raza
                datos["_HISPANC"] = 1 if cod_raza == 8 else 2
            if OPCIONES_GENHLTH[genhlth] is not None:
                datos["GENHLTH"] = OPCIONES_GENHLTH[genhlth]

            if usar_antro and imc_calc is not None:
                datos["WEIGHT2"] = float(peso)
                datos["HEIGHT3"] = float(estatura)
                datos["_BMI5"] = round(float(imc_calc), 2)

            mapeos_simples = [
                ("_SMOKER3", fumador, OPCIONES_FUMADOR),
                ("_TOTINDA", actividad, OPCIONES_SI_NO),
                ("_RFDRHV9", alcohol, OPCIONES_ALCOHOL),
                ("DIABETE4", diabetes, OPCIONES_DIABETES),
                ("CHCKDNY2", renal, OPCIONES_SI_NO),
                ("HAVARTH4", artritis, OPCIONES_SI_NO),
                ("ADDEPEV3", depresion, OPCIONES_SI_NO),
                ("CHCCOPD3", epoc, OPCIONES_SI_NO),
                ("ASTHMA3", asma, OPCIONES_SI_NO),
                ("_INCOMG1", ingreso, OPCIONES_INGRESO),
                ("EDUCA", educa, OPCIONES_EDUCA),
                ("EMPLOY1", empleo, OPCIONES_EMPLEO),
                ("MARITAL", marital, OPCIONES_MARITAL),
                ("RENTHOM1", vivienda, OPCIONES_VIVIENDA),
                ("MEDCOST1", medcost, OPCIONES_SI_NO),
                ("VETERAN3", veteran, OPCIONES_SI_NO),
            ]
            for col, etiqueta_val, mapa in mapeos_simples:
                if mapa[etiqueta_val] is not None:
                    datos[col] = mapa[etiqueta_val]

            if usar_dias:
                datos["PHYSHLTH"] = phys
                datos["MENTHLTH"] = ment

            resultado = predecir_riesgo(datos)
            st.session_state.eval_resultado = resultado
            st.session_state.eval_resumen = _construir_resumen_natural(resultado, datos)

    with col_res:
        st.subheader("Resultado del modelo")
        if st.session_state.eval_resultado is None:
            with st.container(border=True):
                st.markdown(
                    "Completa los campos que desees a la izquierda (o carga uno de los "
                    "ejemplos arriba) y pulsa **Calcular riesgo estimado** para ver la "
                    "probabilidad y los factores SHAP."
                )
        else:
            render_tarjeta_prediccion(st.session_state.eval_resultado)
            st.markdown("")
            if os.environ.get("GEMINI_API_KEY"):
                if st.button(
                    "Analizar este caso con el asistente",
                    icon=":material/chat:",
                    width="stretch",
                ):
                    _encolar_pregunta(st.session_state.eval_resumen)
                    st.rerun()
            else:
                st.caption(
                    "Configura `GEMINI_API_KEY` en `.env` para enviar este caso al asistente."
                )


def render_vista_equidad() -> None:
    st.markdown(
        '<div class="page-header">'
        '<span class="pill-tag">Auditoría del estudio · Validación cruzada 5 pliegues</span>'
        "<h1>Panel de equidad entre modelos</h1>"
        "<p>Explora el desempeño y las brechas de equidad de los cuatro modelos "
        "evaluados en BRFSS 2024 según sexo, raza/etnia e ingreso anual.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2 = st.columns([1.4, 1.0])
        with c1:
            atributo = st.segmented_control(
                "Atributo protegido",
                options=list(ETIQUETAS_ATRIBUTO.keys()),
                format_func=lambda k: ETIQUETAS_ATRIBUTO[k],
                default="raza",
            ) or "raza"
        with c2:
            balanceo = st.segmented_control(
                "Técnica de balanceo",
                options=list(ETIQUETAS_BALANCEO.keys()),
                format_func=lambda k: ETIQUETAS_BALANCEO[k],
                default="smotenc",
            ) or "smotenc"

    datos = _cargar_equidad(atributo, balanceo)
    if "error" in datos:
        st.error(datos["error"])
        return

    resultados = datos["resultados"]
    mejores = datos.get("mejor_por_metrica") or {}

    def _valor_modelo(nombre_modelo: str, metrica: str) -> str:
        for r in resultados:
            if r["modelo"] == nombre_modelo:
                return f"{r[metrica]['media']:.4f}"
        return "—"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            m = mejores.get("auroc", "—")
            st.metric("Mejor AUROC", m, f"Media: {_valor_modelo(m, 'auroc')}", delta_color="off")
    with k2:
        with st.container(border=True):
            m = mejores.get("eod", "—")
            st.metric("Menor EOD", m, f"Media: {_valor_modelo(m, 'eod')}", delta_color="off")
    with k3:
        with st.container(border=True):
            m = mejores.get("disparidad_fpr", "—")
            st.metric(
                "Menor disp. FPR",
                m,
                f"Media: {_valor_modelo(m, 'disparidad_fpr')}",
                delta_color="off",
            )
    with k4:
        with st.container(border=True):
            m = mejores.get("desviacion_calibracion", "—")
            st.metric(
                "Mejor calibración",
                m,
                f"Desv.: {_valor_modelo(m, 'desviacion_calibracion')}",
                delta_color="off",
            )

    g1, g2 = st.columns([1.0, 1.25], gap="large")
    with g1:
        with st.container(border=True):
            st.subheader("Comparación AUROC vs. EOD")
            st.caption("Mayor AUROC indica mejor discriminación; menor EOD indica menor brecha de TPR.")
            df_largo = pd.DataFrame(
                [
                    {"Modelo": r["modelo"], "Métrica": "AUROC", "Valor": r["auroc"]["media"]}
                    for r in resultados
                ]
                + [
                    {"Modelo": r["modelo"], "Métrica": "EOD", "Valor": r["eod"]["media"]}
                    for r in resultados
                ]
            )
            graf = (
                alt.Chart(df_largo)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Modelo:N", title=None, sort="-x"),
                    x=alt.X("Valor:Q", title="Valor promedio (5 pliegues)", scale=alt.Scale(domain=[0, 1])),
                    yOffset="Métrica:N",
                    color=alt.Color(
                        "Métrica:N",
                        scale=alt.Scale(domain=["AUROC", "EOD"], range=["#2A7F8E", "#B83B4A"]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=["Modelo", "Métrica", alt.Tooltip("Valor:Q", format=".4f")],
                )
                .properties(height=250)
            )
            st.altair_chart(graf, width="stretch")

    with g2:
        with st.container(border=True):
            st.subheader("Resumen numérico por modelo")
            st.caption(
                f"Atributo: {ETIQUETAS_ATRIBUTO[atributo]} · Balanceo: {ETIQUETAS_BALANCEO[balanceo]}"
            )
            render_tabla_modelos_html(resultados)

    if balanceo == "smotenc":
        with st.container(border=True):
            h_col1, h_col2 = st.columns([1.4, 1.0])
            h_col1.subheader(f"Desglose por grupo ({ETIQUETAS_ATRIBUTO[atributo]})")
            nombres_modelos = [r["modelo"] for r in resultados]
            modelo_sel = h_col2.selectbox(
                "Modelo a inspeccionar",
                nombres_modelos,
                index=nombres_modelos.index("XGBoost") if "XGBoost" in nombres_modelos else 0,
                label_visibility="collapsed",
            )
            fila_sel = next(r for r in resultados if r["modelo"] == modelo_sel)
            grupos = fila_sel.get("grupos") or []

            if grupos:
                df_g = pd.DataFrame(grupos)
                df_g["TPR (%)"] = df_g["tpr"] * 100.0
                df_g["FPR (%)"] = df_g["fpr"] * 100.0
                df_g["Etiqueta"] = df_g.apply(
                    lambda row: f"{row['grupo']} *" if row["muestra_pequena"] else row["grupo"],
                    axis=1,
                )

                df_g_largo = pd.melt(
                    df_g,
                    id_vars=["Etiqueta", "n_total", "calibracion", "muestra_pequena"],
                    value_vars=["TPR (%)", "FPR (%)"],
                    var_name="Tasa",
                    value_name="Porcentaje",
                )
                altura = max(210, len(grupos) * 42)
                graf_g = (
                    alt.Chart(df_g_largo)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        y=alt.Y("Etiqueta:N", title=None, sort=df_g["Etiqueta"].tolist()),
                        x=alt.X("Porcentaje:Q", title="Porcentaje (%)", scale=alt.Scale(domain=[0, 100])),
                        yOffset="Tasa:N",
                        color=alt.Color(
                            "Tasa:N",
                            scale=alt.Scale(domain=["TPR (%)", "FPR (%)"], range=["#2A7F8E", "#D9822B"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Etiqueta:N", title="Grupo"),
                            "Tasa:N",
                            alt.Tooltip("Porcentaje:Q", format=".1f", title="Valor (%)"),
                            alt.Tooltip("n_total:Q", format=",", title="Registros totales"),
                            alt.Tooltip("calibracion:Q", format=".3f", title="Calibración"),
                        ],
                    )
                    .properties(height=altura)
                )
                st.altair_chart(graf_g, width="stretch")

                if any(g["muestra_pequena"] for g in grupos):
                    st.caption(
                        "`*` Grupos con menos de 1,000 registros promedio por pliegue: sus tasas "
                        "presentan mayor variabilidad estadística."
                    )

                render_tabla_grupos_html(grupos)
    else:
        st.info(
            "Para `class_weight` solo se almacenaron métricas agregadas por modelo y "
            "pliegue (sin desglose por subgrupo). Un EOD bajo en esta configuración debe "
            "interpretarse con cautela porque no muestra la TPR alcanzada en cada grupo."
        )

    for adv in datos.get("advertencias") or []:
        st.caption(f"Nota metodológica: {adv}")

    with st.expander("Guía rápida de métricas", expanded=False):
        st.markdown(
            "- **AUROC:** capacidad de distinguir casos con y sin riesgo (`0.5` = azar, `1.0` = perfecto).\n"
            "- **TPR (sensibilidad):** porcentaje de casos reales detectados por el modelo (umbral `0.5`).\n"
            "- **FPR (falsos positivos):** porcentaje de personas sin riesgo marcadas por error como en riesgo.\n"
            "- **EOD (Equal Opportunity Difference):** diferencia entre la TPR más alta y la más baja entre grupos. "
            "Un valor bajo solo es positivo si la TPR de los grupos también es alta.\n"
            "- **Calibración:** razón riesgo predicho / riesgo real (`1.0` es ideal; `> 1` sobreestima el riesgo)."
        )


# ------------------------------------------------------------------ entrada


def main() -> None:
    _inicializar_estado()
    vista = render_sidebar()

    if vista == "Asistente conversacional":
        render_vista_chat()
    elif vista == "Evaluación directa":
        render_vista_evaluacion()
    else:
        render_vista_equidad()


if __name__ == "__main__":
    main()
