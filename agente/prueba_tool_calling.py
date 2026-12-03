"""Prueba minima: confirmar que el tool calling funciona de punta a punta antes de conectar XGBoost."""
import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.path.append("..")
load_dotenv()

cliente = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def sumar(a: int, b: int) -> int:
    """Suma dos numeros enteros."""
    return a + b


config = types.GenerateContentConfig(
    tools=[sumar],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

chat = cliente.chats.create(model="gemini-3.5-flash-lite", config=config)

respuesta = chat.send_message("Cuanto es 47 + 85? Usa la herramienta para calcularlo.")

parte = respuesta.candidates[0].content.parts[0]
if parte.function_call:
    print("El modelo pidio llamar:", parte.function_call.name, parte.function_call.args)
    resultado = sumar(**parte.function_call.args)
    print("Resultado real de la funcion:", resultado)

    respuesta_final = chat.send_message(
        types.Part.from_function_response(name="sumar", response={"resultado": resultado})
    )
    print("Respuesta final del agente:", respuesta_final.text)
else:
    print("Respuesta directa (sin tool call):", respuesta.text)
