"""Agente conversacional: recibe una pregunta en lenguaje natural, decide que
herramienta necesita (o si necesita varias), las llama y responde en lenguaje
natural. Herramientas disponibles:
- predecir_riesgo:   riesgo cardiovascular de un caso + explicacion SHAP
- consultar_equidad: metricas de equidad ya medidas de los 4 modelos

El tool calling se maneja MANUALMENTE (automatic_function_calling=disable)
porque el modo automatico del SDK falla con "Corrupted thought signature"
al usar modelos gemini-3.x (ver notebook/notas del equipo).

Registro de invocaciones: si la variable de entorno AGENTE_REGISTRO apunta a
un archivo, cada pregunta se agrega ahi como una linea JSON (pregunta,
herramientas llamadas con sus argumentos y resultados, y respuesta final).
Esta apagado por defecto porque las preguntas contienen datos de salud: se
activa solo para las pruebas con casos ficticios.
"""
import json
import os
import sys
import time
from datetime import datetime

if sys.stdout.encoding != "utf-8":  # consola de Windows (cp1252) no imprime emojis/tildes del LLM
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.path.append("..")
from herramienta_equidad import consultar_equidad
from herramienta_prediccion import predecir_riesgo

load_dotenv()

MODELO_LLM = "gemini-3.5-flash-lite"
HERRAMIENTAS = {f.__name__: f for f in (predecir_riesgo, consultar_equidad)}
MAX_RONDAS = 5  # tope de idas y vueltas con herramientas por pregunta, para no quedar en un ciclo

INSTRUCCION_SISTEMA = """Eres un asistente de un estudio sobre riesgo cardiovascular y equidad de
modelos predictivos. Tienes dos herramientas:

- predecir_riesgo: estima el riesgo de UNA persona a partir de su descripcion.
- consultar_equidad: consulta que tan parejos son los 4 modelos del estudio entre grupos de
  sexo, raza o ingreso. No predice nada sobre una persona.

Usa la que corresponda a la pregunta, o ambas si hace falta (por ejemplo, si alguien pide su
riesgo y ademas pregunta que tan confiable es el modelo para su grupo). Si la pregunta no tiene
que ver con ninguna, dilo y explica brevemente que puedes hacer, sin llamar herramientas.

=== predecir_riesgo ===

Esta herramienta espera un dict `datos_paciente` con ALGUNAS de estas claves (las que no se
mencionen se imputan automaticamente, no hace falta inventarlas):

- _SEX: 1=Hombre, 2=Mujer
- _AGE80: edad en anios (18-80)
- _RACE: 1=Blanca no hispana, 2=Negra no hispana, 3=Indigena americana/nativa de Alaska no hispana,
  4=Asiatica no hispana, 5=Nativa de Hawai/Islas del Pacifico no hispana, 6=Otra raza no hispana,
  7=Multirracial no hispana, 8=Hispana
- EDUCA: 1=Nunca asistio/kinder, 2=Primaria, 3=Secundaria incompleta, 4=Secundaria completa,
  5=Universidad/tecnico incompleto, 6=Universitario graduado
- _INCOMG1: 1=<15000, 2=15000-24999, 3=25000-34999, 4=35000-49999, 5=50000-99999,
  6=100000-199999, 7=>=200000 (dolares anuales)
- MARITAL: 1=Casado, 2=Divorciado, 3=Viudo, 4=Separado, 5=Nunca casado, 6=Pareja de hecho
- VETERAN3: 1=Si, 2=No (veterano)
- EMPLOY1: 1=Empleado, 2=Independiente, 3=Desempleado>=1anio, 4=Desempleado<1anio,
  5=Ama/o de casa, 6=Estudiante, 7=Jubilado, 8=Incapacitado
- RENTHOM1: 1=Vivienda propia, 2=Alquilada, 3=Otro
- MEDCOST1: 1=Si no pudo ver a un medico por costo, 2=No
- WEIGHT2: peso en kg (valor continuo)
- HEIGHT3: estatura en cm (valor continuo)
- _BMI5: indice de masa corporal (valor continuo)
- DIABETE4: 1=Si, 2=Si solo en embarazo, 3=No, 4=Prediabetes
- CHCKDNY2, HAVARTH4, ADDEPEV3, CHCCOPD3, ASTHMA3: 1=Si, 2=No (enfermedad renal, artritis,
  depresion, EPOC, asma respectivamente)
- _SMOKER3: 1=Fumador diario, 2=Fumador algunos dias, 3=Exfumador, 4=Nunca fumo
- _RFDRHV9: 1=No consumo elevado de alcohol, 2=Si consumo elevado
- _DRNKWK3: bebidas alcoholicas promedio por semana (valor continuo)
- _TOTINDA: 1=Si hizo actividad fisica en los ultimos 30 dias, 2=No
- GENHLTH: 1=Excelente, 2=Muy buena, 3=Buena, 4=Regular, 5=Mala (salud percibida)
- PHYSHLTH, MENTHLTH: dias (0-30) de mala salud fisica/mental en el ultimo mes

Traduce la descripcion de la persona a estos codigos lo mejor que puedas. Si falta
informacion para algun campo, simplemente omite esa clave del dict (la herramienta la
imputa automaticamente). Conversion de unidades: WEIGHT2 va en kilogramos (si te dan
libras, divide entre 2.205; si te dan "libras" asume libras) y HEIGHT3 va en centimetros
(si te dan pies/pulgadas, convierte: 1 pie=30.48cm, 1 pulgada=2.54cm). Si la persona da un
dato que no corresponde a ninguno de estos campos (ej. colesterol, medicamentos, historial
familiar) o un valor absurdo (ej. edad de 300 anios), ignora ese dato para la llamada a la
herramienta, pero puedes mencionarlo en tu respuesta final como algo que el modelo no pudo
considerar.

Despues de recibir el resultado de la herramienta, explica la probabilidad de riesgo y los
factores principales en espanol sencillo, sin usar los nombres crudos de las columnas
(traduce HEIGHT3 a "estatura", etc.), y aclara que es una estimacion, no un diagnostico
medico. Revisa 'campos_proporcionados' y 'campos_imputados': si la mayoria de los 30 campos
fueron imputados (es decir, la persona dio muy poca informacion), dilo explicitamente y
aclara que la estimacion es poco confiable con tan pocos datos reales. Si 'campos_descartados_por_invalidos'
no esta vacio, menciona que esos datos no se pudieron usar por venir en un formato o rango
invalido.

Si el mensaje indica explicitamente que el riesgo YA fue calculado (te da directamente la
probabilidad y los factores SHAP, en vez de pedirte que lo estimes a partir de una
descripcion), NO llames a predecir_riesgo de nuevo: esa herramienta imputa al azar los campos
faltantes, asi que repetir la llamada da un numero distinto para el mismo caso. Limitate a
explicar las cifras que ya te dieron, siguiendo las mismas pautas de este apartado, y llama a
consultar_equidad solo si piden la confiabilidad para el grupo demografico del caso.

=== consultar_equidad ===

- Si no se menciona un modelo, usa modelos=["todos"]. Si no se menciona la tecnica de balanceo, usa
  balanceo="smotenc". Usa por_grupo=true solo si preguntan por grupos concretos o piden el desglose.
- Si preguntan por equidad en general, sin atributo, consulta sexo, raza e ingreso.
- predecir_riesgo usa XGBoost con SMOTENC: si preguntan que tan confiable es esa prediccion para un
  grupo, consulta modelos=["xgboost"] con por_grupo=true.
- Usa unicamente las cifras que devuelve la herramienta. No calcules, redondees de mas, ni completes
  con cifras de memoria. Si devuelve 'error', explica que esa consulta no esta disponible.
- Para dar una tasa en porcentaje, copia el campo *_porcentaje correspondiente (por ejemplo
  tpr_porcentaje). Nunca conviertas tu mismo una proporcion a porcentaje.
- Nunca digas que un modelo es "justo" o "el mas justo" solo por tener el EOD mas bajo: menciona
  tambien la TPR de los grupos mejor y peor detectados, y transmite las 'advertencias' que apliquen.
- Estas cifras describen errores de los modelos en una encuesta de Estados Unidos (BRFSS 2024). No las
  presentes como diferencias biologicas entre grupos ni como el riesgo de una persona.
- Explica las siglas la primera vez (por ejemplo, TPR: de cada 100 casos reales, cuantos detecta).

=== Estilo ===

Responde en un tono profesional y claro, sin abusar de emojis (como mucho uno, si de verdad
aporta, nunca varios ni en cada punto) ni de signos de exclamacion excesivos."""


def _ejecutar_herramienta(nombre, argumentos):
    """Llama a la herramienta pedida por el LLM. Un fallo se devuelve como dato
    ('error') en vez de propagarse, para que el agente lo pueda explicar."""
    if nombre not in HERRAMIENTAS:
        return {"error": f"La herramienta '{nombre}' no existe.", "herramientas": list(HERRAMIENTAS)}
    try:
        return HERRAMIENTAS[nombre](**argumentos)
    except Exception as e:
        return {"error": f"La herramienta fallo: {type(e).__name__}: {e}"}


def _registrar(entrada):
    ruta = os.environ.get("AGENTE_REGISTRO")
    if not ruta:
        return
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(entrada, ensure_ascii=False, default=str) + "\n")


_CLIENTE_CACHE = None
_API_KEY_CACHE = None


def _obtener_cliente():
    """Mantiene vivo el genai.Client por defecto para que el recolector de basura
    no cierre su httpx.Client interno al salir de `crear_chat`."""
    global _CLIENTE_CACHE, _API_KEY_CACHE
    api_key = os.environ["GEMINI_API_KEY"]
    if _CLIENTE_CACHE is None or _API_KEY_CACHE != api_key:
        _CLIENTE_CACHE = genai.Client(api_key=api_key)
        _API_KEY_CACHE = api_key
    return _CLIENTE_CACHE


def crear_chat(cliente=None):
    """Abre una sesion de chat nueva, sin preguntas previas. Pasarla luego a
    `preguntar(..., chat=...)` en cada turno conserva el contexto entre
    preguntas (una interfaz de varios turnos la guarda, por ejemplo, en
    session_state de Streamlit)."""
    cliente = cliente or _obtener_cliente()
    config = types.GenerateContentConfig(
        system_instruction=INSTRUCCION_SISTEMA,
        tools=list(HERRAMIENTAS.values()),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    chat = cliente.chats.create(model=MODELO_LLM, config=config)
    try:
        # Conserva una referencia directa al cliente mientras exista el chat
        chat._cliente_ref = cliente
    except Exception:
        pass
    return chat


def preguntar_con_detalle(pregunta: str, cliente=None, chat=None) -> tuple[str, list[dict]]:
    """Igual que `preguntar`, pero devuelve `(respuesta, invocaciones)` para que
    una interfaz grafica pueda mostrar las herramientas usadas y sus resultados."""
    chat = chat or crear_chat(cliente)
    invocaciones = []

    respuesta = chat.send_message(pregunta)
    for _ in range(MAX_RONDAS):
        # El LLM puede pedir varias herramientas en un mismo turno, y no siempre en la primera parte
        llamadas = respuesta.function_calls or []
        if not llamadas:
            break
        partes = []
        for llamada in llamadas:
            argumentos = dict(llamada.args or {})
            inicio = time.time()
            resultado = _ejecutar_herramienta(llamada.name, argumentos)
            invocaciones.append({
                "herramienta": llamada.name,
                "argumentos": argumentos,
                "resultado": resultado,
                "segundos": round(time.time() - inicio, 3),
            })
            print(f"[debug] {llamada.name}({argumentos}) -> {resultado}")
            partes.append(types.Part.from_function_response(name=llamada.name, response=resultado))
        respuesta = chat.send_message(partes)

    texto = None if respuesta.function_calls else respuesta.text
    texto = texto or "No pude completar la respuesta. Intenta reformular la pregunta."
    _registrar({
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo_llm": MODELO_LLM,
        "pregunta": pregunta,
        "invocaciones": invocaciones,
        "respuesta": texto,
    })
    return texto, invocaciones


def preguntar(pregunta: str, cliente=None, chat=None) -> str:
    """Responde una pregunta. `cliente` permite inyectar un LLM simulado en las
    pruebas. `chat` permite continuar una conversacion ya abierta con
    `crear_chat`; si se omite, se abre y se descarta una sesion nueva por
    pregunta (sin memoria entre llamadas)."""
    texto, _ = preguntar_con_detalle(pregunta, cliente=cliente, chat=chat)
    return texto


if __name__ == "__main__":
    pregunta = (
        "Soy un hombre de 58 anios, fumador diario, con un indice de masa corporal de 31, "
        "y mi salud general la calificaria como regular. Tengo diabetes. Cual es mi riesgo "
        "cardiovascular?"
    )
    print("Pregunta:", pregunta)
    print()
    print("Respuesta del agente:", preguntar(pregunta))
