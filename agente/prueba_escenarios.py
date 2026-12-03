"""Prueba el agente con preguntas 'desordenadas': poca informacion, unidades
no metricas, datos irrelevantes o inventados, valores absurdos."""
from agente import preguntar

ESCENARIOS = [
    "Tengo riesgo cardiovascular?",
    "Peso 190 libras y mido 5 pies 10 pulgadas, tengo 45 anios, soy mujer, fumo diario.",
    "Tengo colesterol alto, tomo losartan, mi papa tuvo un infarto. Tengo 60 anios y fumo de vez en cuando.",
    "Tengo 300 anios y peso 5000 kg, fumo diario.",
    "Fumo de vez en cuando, bebo socialmente, mi salud esta mas o menos. Soy hombre.",
]

for i, pregunta in enumerate(ESCENARIOS):
    print(f"\n{'='*70}\nEscenario {i+1}: {pregunta}")
    try:
        print("->", preguntar(pregunta))
    except Exception as e:
        print("ERROR:", type(e).__name__, e)
