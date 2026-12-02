# Modelo predictivo de deserción estudiantil

Proyecto de aprendizaje automático desarrollado para la Materia de Implementación de Modelos de Aprendizaje Automático con el objetivo de predecir el riesgo de deserción estudiantil a partir de variables académicas y sociodemográficas.

## Estructura del proyecto

- `notebooks/`: Desarrollo paso a paso en Google Colab (EDA, ingeniería de características, entrenamiento y evaluación de modelos).

## Metodología

1. **Análisis Exploratorio y Limpieza (EDA):** Revisión de valores faltantes, distribución de clases y análisis de variables.
2. **Preprocesamiento:** Codificación de variables categóricas, escalado y prevención de filtrado de datos mediante pipelines.
3. **Modelado y Evaluación:** Entrenamiento y ajuste de hiperparámetros de distintos clasificadores binarios, comparados mediante validación cruzada y métricas de clasificación (ROC-AUC, F1-score, Precision, Recall).

## Ejecución en Google Colab

Los notebooks pueden abrirse directamente desde GitHub usando la extensión **Open in Colab** o cargándolos desde `Archivo > Abrir notebook > GitHub`.

## Requisitos

```bash
pip install -r requirements.txt
