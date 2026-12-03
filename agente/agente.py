"""Agente conversacional: recibe una pregunta en lenguaje natural, decide si
necesita predecir el riesgo cardiovascular de un caso, llama a la
herramienta correspondiente, y responde en lenguaje natural.

El tool calling se maneja MANUALMENTE (automatic_function_calling=disable)
porque el modo automatico del SDK falla con "Corrupted thought signature"
al usar modelos gemini-3.x (ver notebook/notas del equipo).
"""
import os
import sys

if sys.stdout.encoding != "utf-8":  # consola de Windows (cp1252) no imprime emojis/tildes del LLM
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.path.append("..")
from herramienta_prediccion import predecir_riesgo

load_dotenv()

MODELO_LLM = "gemini-3.5-flash-lite"

INSTRUCCION_SISTEMA = """Eres un asistente que estima el riesgo cardiovascular de una persona a
partir de una descripcion en lenguaje natural, usando la herramienta predecir_riesgo.

Esa herramienta espera un dict `datos_paciente` con ALGUNAS de estas claves (las que no se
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

Responde en un tono profesional y claro, sin abusar de emojis (como mucho uno, si de verdad
aporta, nunca varios ni en cada punto) ni de signos de exclamacion excesivos."""


def preguntar(pregunta: str) -> str:
    cliente = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        system_instruction=INSTRUCCION_SISTEMA,
        tools=[predecir_riesgo],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    chat = cliente.chats.create(model=MODELO_LLM, config=config)

    respuesta = chat.send_message(pregunta)
    parte = respuesta.candidates[0].content.parts[0]

    if parte.function_call and parte.function_call.name == "predecir_riesgo":
        argumentos = dict(parte.function_call.args)
        print("[debug] datos_paciente interpretado por el LLM:", argumentos)
        resultado = predecir_riesgo(**argumentos)
        print("[debug] resultado crudo de la herramienta:", resultado)

        respuesta = chat.send_message(
            types.Part.from_function_response(name="predecir_riesgo", response=resultado)
        )

    return respuesta.text


if __name__ == "__main__":
    pregunta = (
        "Soy un hombre de 58 anios, fumador diario, con un indice de masa corporal de 31, "
        "y mi salud general la calificaria como regular. Tengo diabetes. Cual es mi riesgo "
        "cardiovascular?"
    )
    print("Pregunta:", pregunta)
    print()
    print("Respuesta del agente:", preguntar(pregunta))
