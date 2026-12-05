# Predicción de Enfermedades Cardiovasculares

## Integrantes

- Daniel de Jesús Alemán Ruiz | 2023051957
- Sebastián Rodríguez Sánchez | 2023074446
- Lindsay Marín Sánchez       | 2024163904

## Información del Curso

- **Curso:** IC6200 — Inteligencia Artificial
- **Profesor:** Kenneth Obando Rodríguez
- **II Semestre, 2026**

---



Este proyecto se enfoca en la predicción de enfermedades cardiovasculares utilizando técnicas de inteligencia artificial. Para el desarrollo del análisis, se seleccionó el conjunto de datos BRFSS 2024, el cual proviene de encuestas telefónicas sobre factores de riesgo de salud. El proceso de preparación de los datos involucró el procesamiento del archivo original en formato `.xpt`, del cual se seleccionaron 33 atributos de interés.

Adicionalmente, el repositorio incluye un documento formal elaborado en LaTeX que contiene la documentación del proyecto y sus respectivas bibliografías.

## Estructura del repositorio

- `Dataset/`: dataset limpio (`brfss_2024_cvd_fairness_clean.csv`) y diccionario de datos.
- `scripts/`: scripts de extracción, análisis exploratorio, generación de figuras, y el pipeline de preprocesamiento compartido (`pipeline.py`, `preprocesar_pliegues.py`), y los experimentos complementarios de Random Forest (`experimentos_rf.py`).
- `notebooks/`: un cuaderno de Jupyter por modelo (`03_xgboost.ipynb`, etc.), donde se entrena y evalúa cada uno bajo el mismo protocolo experimental; más la comparación entre modelos (`05`), la sensibilidad de la imputación de ingreso (`06`) y el análisis de *one-hot* y de la brecha por raza en Random Forest (`07`).
- `results/`: métricas de cada modelo por pliegue, en `.csv` (`metrics_<modelo>.csv`, `detalle_<modelo>.csv`), y figuras.
- `agente/`: agente conversacional (`agente.py`), su interfaz de chat (`interfaz.py`), sus dos herramientas (`herramienta_prediccion.py`, `herramienta_equidad.py`) y sus pruebas.
- `data_procesada/`: caché local de los datos ya preprocesados por pliegue (generada por `preprocesar_pliegues.py`). **No se sube al repositorio** (ver `.gitignore`); cada integrante la genera una vez en su propia máquina.
- `Documentacion/`: artículo en LaTeX (`main.tex`), referencias y figuras.

## Cómo correr los scripts de análisis exploratorio

```bash
pip install -r requirements.txt
cd scripts
python balance_check.py              # desbalance de clases por género y raza
python gen_balance_chart.py          # regenera la Figura 2 del paper
python gen_missing_values_chart.py   # regenera la Figura 4 del paper
```

## Cómo correr los notebooks de modelado

Antes de abrir cualquier notebook de `notebooks/`, hay que generar el caché de datos preprocesados **una sola vez por máquina** (tarda unos 15 minutos, porque incluye SMOTENC, que es lento):

```bash
pip install -r requirements.txt
python scripts/preprocesar_pliegues.py
```

Esto genera `data_procesada/` con los 5 pliegues ya imputados, normalizados y balanceados (y la partición de ajuste de hiperparámetros). Una vez generado, cada notebook de `notebooks/` solo lee esos archivos — no hace falta volver a correr el script salvo que cambie `scripts/pipeline.py` (en ese caso, hay que regenerar el caché para que quede consistente).

### Experimentos complementarios de Random Forest

`notebooks/07_rf_onehot_y_raza.ipynb` necesita además las predicciones de cinco variantes del modelo (con los mismos pliegues, hiperparámetros y semillas). Tardan varias horas en total; se puede interrumpir y volver a correr, porque los pliegues ya guardados se saltan:

```bash
python scripts/experimentos_rf.py
```

## Agente conversacional

Responde preguntas en lenguaje natural con dos herramientas: `predecir_riesgo` (riesgo de un caso con XGBoost y explicación SHAP) y `consultar_equidad` (métricas de equidad de los cuatro modelos, leídas de `results/`).

La interfaz usa Streamlit, que en algunos equipos entra en conflicto de versiones con otras librerías instaladas globalmente (`starlette`/`fastapi`). Por eso se recomienda un entorno virtual propio del proyecto. Parado en la raíz del repositorio:

**1. Crear y activar el entorno virtual, e instalar dependencias** (una sola vez; la activación hay que repetirla cada vez que abras una terminal nueva):

```bash
python -m venv .venv
source .venv/Scripts/activate   # Git Bash en Windows (ver variantes abajo)
pip install -r requirements.txt
```

Variantes de activación según la terminal:

```bash
.venv\Scripts\activate.bat     # Windows, CMD
.venv\Scripts\Activate.ps1     # Windows, PowerShell
source .venv/Scripts/activate  # Windows, Git Bash
source .venv/bin/activate      # Linux / Mac
```

Va a ver `(.venv)` al inicio del prompt si quedó activado.

**2. Crear el archivo de la llave** (una sola vez, cada integrante usa la suya, ver [Google AI Studio](https://aistudio.google.com/apikey)): crear un archivo `.env` en la raíz del repositorio con una línea `GEMINI_API_KEY=<llave propia>` (no se sube al repositorio).

**3. Generar el modelo que usa la herramienta de predicción** (una sola vez):

```bash
cd agente
python entrenar_modelo_final.py
```

**4. Correr la interfaz** (con el entorno activado y parado en `agente/`):

```bash
streamlit run interfaz.py
```

También se puede usar el agente sin interfaz gráfica, desde `agente/`: `python agente.py`.

### Pruebas

```bash
python -m pytest agente/test_agente.py     # herramienta de equidad y orquestación; no necesita llave ni modelo
cd agente && python prueba_equidad.py      # 8 preguntas con el LLM real; necesita los pasos 1 y 2
```

`prueba_equidad.py` deja la evidencia en `agente/registros/escenarios_equidad.jsonl`: una línea por pregunta con las herramientas invocadas, sus argumentos, sus resultados y la respuesta. Para registrar otras conversaciones, definir la variable de entorno `AGENTE_REGISTRO` con la ruta del archivo. Está apagado por defecto porque las preguntas pueden contener datos de salud; usarlo solo con casos ficticios.

## Declaración de uso de IA — Etapa 2

Durante esta etapa se emplearon herramientas de inteligencia artificial como apoyo en tareas puntuales de implementación, redacción técnica y visualización, sin sustituir las decisiones metodológicas, la ejecución experimental ni la verificación de los resultados.

- **Daniel Alemán (XGBoost, pipeline compartido, comparación y análisis de sensibilidad — Claude):** Se utilizó **Claude** para estructurar en código decisiones previamente definidas por el equipo (`scripts/pipeline.py`, `scripts/preprocesar_pliegues.py`), mejorar la redacción y el formato de las celdas explicativas en `notebooks/03_xgboost.ipynb`, `05_comparacion_resultados.ipynb` y `06_sensibilidad_ingreso.ipynb`, y generar el código en `matplotlib` para las figuras comparativas a partir de métricas ya calculadas. Asimismo, se empleó el asistente para aclarar conceptos metodológicos (SMOTE/SMOTENC, calibración por grupo y prevención de fuga de datos) antes de su aplicación. Todos los experimentos, hiperparámetros y resultados numéricos (AUROC y métricas de equidad) fueron ejecutados, verificados e interpretados manualmente durante esta revisión, se identificó incluso que SMOTE estándar interpolaba numéricamente variables categóricas sin sentido y se corrigió el flujo completo migrando a SMOTENC.
- **Sebastián Rodríguez (Random Forest — Claude):** Se utilizó **Claude** (mediante Claude Code) como asistente de programación para `notebooks/04_random_forest.ipynb`. El asistente apoyó en generar el código del cuaderno a partir del protocolo ya definido por el equipo (`scripts/pipeline.py` y la estructura de `03_xgboost.ipynb`), en ejecutar el cuaderno completo y en redactar las celdas explicativas a partir de las salidas obtenidas. También se usó para resolver problemas de ejecución causados por la memoria disponible en la máquina (≈2 GB libres): propuso reducir el tamaño de los bloques de cálculo al generar el caché con SMOTENC, entrenar el bosque por bloques de 25 árboles (equivalente a un único bosque, ya que su predicción es el promedio de los árboles) y calcular SHAP exacto sobre un bloque de árboles, verificado con SHAP aproximado sobre el bosque completo. Las decisiones sobre el alcance del cuaderno, el espacio de búsqueda de hiperparámetros y las soluciones adoptadas fueron tomadas por el autor, y los valores reportados en el texto se verificaron contra los CSV generados en `results/`.
- **Lindsay Marín (Regresión Logística y SVM lineal — DeepSeek-V4-Flash):** Se utilizó la última versión de la inteligencia artificial de Deepseek para agilizar el proceso de crear gráficos con la biblioteca ‘matplotlib.pyplot’. Esto incluye generar gráficos de columnas y de curvas. Los parámetros de cada gráfico se editaron de forma manual para mejorar la estética y legibilidad. Otro uso fue el de consultar sobre los hiperparámetros con los que trabajan las bibliotecas y recopilar información de su comportamiento sobre el dataset. Por ejemplo, en regresión logística estaban los algoritmos de `solver` y `penalty` propios de la clase LogisticRegression en scikit-learn que debían ser configurados. A su vez, se utilizó para recomendar valores para los hiperparámetros ya conocidos, de estos se busca el mejor mediante el Ajuste de hiperparámetros. Finalmente, se trabajó con IA para corregir errores de código provocados por la forma en que el volumen de datos interactúa con los modelos. Usar inteligencia artificial redujo el tiempo utilizado para corregir bugs.

La búsqueda de literatura, el diseño experimental y la interpretación final de los hallazgos fueron realizados íntegramente por los autores.

## Declaración de uso de IA — Etapa 3

- **Sebastián Rodríguez (herramienta de equidad y análisis de Random Forest — Claude):** Se usó Claude (Claude Code) como asistente de programación para la herramienta de equidad del agente y sus pruebas, y para los experimentos del notebook 07, además de apoyo en la redacción y en la verificación de las citas del artículo. Los resultados fueron revisados por el autor.

- **Daniel Alemán (agente, interfaz, artículo y cierre — Claude y Gemini):**
  - **Claude (Claude Code):** desarrollo y pruebas de la herramienta de predicción en vivo con SHAP (`herramienta_prediccion.py`, `entrenar_modelo_final.py`) e interfaz en Streamlit (`interfaz.py`, incluida la corrección de inconsistencias entre vistas); redacción inicial de Resultados, Discusión, Conclusiones, Arquitectura del Agente y Resumen; diagrama de arquitectura del agente; búsqueda y verificación de fuentes epidemiológicas.
  - **Gemini:** además de operar como el LLM interno del agente, se utilizó al cierre para revisar consistencia, redacción y formato en `main.tex` y `references.bib`, reordenar las secciones finales y ajustar figuras/tablas, regenerar `pipeline_diagrama.png` (`scripts/gen_pipeline_diagrama.py`) y `results/metrics_regresionlogistica_class_weight.csv`, verificar las pruebas del agente y organizar los *commits* finales.
  - Todos los resultados y cambios fueron revisados y verificados manualmente por el autor.

- **Lindsay Marín (Correccion de código de la etapa 2 - DeepSeek-V4-Flash):** Se usó DeepSeek para facilitar la corrección de fallos en el código correspondientes a las correcciones de la etapa 2. Esto implica utilizarla para aplicar one-hot encoding en los notebooks de modelos lineales y mantener el funcionamiento del notebook intacto. Las conclusiones fueron reescritas por el estudiante según los nuevos resultados en cada uno de los cuadernos que requerían una actualización, incluidos:  `notebooks/01_regresionlogistica.ipynb`,  `notebooks/02_SVMlineal.ipynb` y  `notebooks/05_comparacion_resultados.ipynb`. El uso de IA se limitó unicamente a la aplicación de one-hot encoding en los modelos.
