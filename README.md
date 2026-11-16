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
- `scripts/`: scripts de extracción, análisis exploratorio, generación de figuras, y el pipeline de preprocesamiento compartido (`pipeline.py`, `preprocesar_pliegues.py`).
- `notebooks/`: un cuaderno de Jupyter por modelo (`03_xgboost.ipynb`, etc.), donde se entrena y evalúa cada uno bajo el mismo protocolo experimental.
- `results/`: métricas de cada modelo por pliegue, en `.csv` (`metrics_<modelo>.csv`, `detalle_<modelo>.csv`).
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

## Declaración de uso de IA — Etapa 2

Durante esta etapa se emplearon herramientas de inteligencia artificial como apoyo en tareas puntuales de implementación, redacción técnica y visualización, sin sustituir las decisiones metodológicas, la ejecución experimental ni la verificación de los resultados.

- **Daniel Alemán (XGBoost, pipeline compartido, comparación y análisis de sensibilidad — Claude):** Se utilizó **Claude** para estructurar en código decisiones previamente definidas por el equipo (`scripts/pipeline.py`, `scripts/preprocesar_pliegues.py`), mejorar la redacción y el formato de las celdas explicativas en `notebooks/03_xgboost.ipynb`, `05_comparacion_resultados.ipynb` y `06_sensibilidad_ingreso.ipynb`, y generar el código en `matplotlib` para las figuras comparativas a partir de métricas ya calculadas. Asimismo, se empleó el asistente para aclarar conceptos metodológicos (SMOTE/SMOTENC, calibración por grupo y prevención de fuga de datos) antes de su aplicación. Todos los experimentos, hiperparámetros y resultados numéricos (AUROC y métricas de equidad) fueron ejecutados, verificados e interpretados manualmente durante esta revisión, se identificó incluso que SMOTE estándar interpolaba numéricamente variables categóricas sin sentido y se corrigió el flujo completo migrando a SMOTENC.
- **Sebastián Rodríguez (Random Forest — Claude):** Se utilizó **Claude** (mediante Claude Code) como asistente de programación para `notebooks/04_random_forest.ipynb`. El asistente apoyó en generar el código del cuaderno a partir del protocolo ya definido por el equipo (`scripts/pipeline.py` y la estructura de `03_xgboost.ipynb`), en ejecutar el cuaderno completo y en redactar las celdas explicativas a partir de las salidas obtenidas. También se usó para resolver problemas de ejecución causados por la memoria disponible en la máquina (≈2 GB libres): propuso reducir el tamaño de los bloques de cálculo al generar el caché con SMOTENC, entrenar el bosque por bloques de 25 árboles (equivalente a un único bosque, ya que su predicción es el promedio de los árboles) y calcular SHAP exacto sobre un bloque de árboles, verificado con SHAP aproximado sobre el bosque completo. Las decisiones sobre el alcance del cuaderno, el espacio de búsqueda de hiperparámetros y las soluciones adoptadas fueron tomadas por el autor, y los valores reportados en el texto se verificaron contra los CSV generados en `results/`.
- **Lindsay Marín (Regresión Logística y SVM lineal — DeepSeek-V4-Flash):** Se utilizó la última versión de la inteligencia artificial de Deepseek para agilizar el proceso de crear gráficos con la biblioteca ‘matplotlib.pyplot’. Esto incluye generar gráficos de columnas y de curvas. Los parámetros de cada gráfico se editaron de forma manual para mejorar la estética y legibilidad. Otro uso fue el de consultar sobre los hiperparámetros con los que trabajan las bibliotecas y recopilar información de su comportamiento sobre el dataset. Por ejemplo, en regresión logística estaban los algoritmos de `solver` y `penalty` propios de la clase LogisticRegression en scikit-learn que debían ser configurados. A su vez, se utilizó para recomendar valores para los hiperparámetros ya conocidos, de estos se busca el mejor mediante el Ajuste de hiperparámetros. Finalmente, se trabajó con IA para corregir errores de código provocados por la forma en que el volumen de datos interactúa con los modelos. Usar inteligencia artificial redujo el tiempo utilizado para corregir bugs.

La búsqueda de literatura, el diseño experimental y la interpretación final de los hallazgos fueron realizados íntegramente por los autores.

