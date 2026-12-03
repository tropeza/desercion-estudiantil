# Modelo predictivo de deserción estudiantil

Modelo predictivo creado para la Materia **Implementación de modelos de aprendizaje automático** de la Maestría en Análisis y Gestión de Datos (FCE-UBA).
Estima si un estudiante tiene probabilidades de desertar.

## Cómo está hecha

1. El modelo (pipeline de scikit-learn: preprocesamiento + `LogisticRegression`) se entrena en Colab.
2. Se empaqueta con **MLflow** (`mlflow.sklearn.save_model`) en la carpeta `model/`.
3. La app (`app.py`, con **Streamlit**) carga el paquete con `mlflow.pyfunc.load_model` y expone:
   - un formulario para predecir un caso,
   - la carga de un CSV para predecir un lote.

## Estructura del proyecto

- `notebooks/`: Desarrollo paso a paso en Google Colab (EDA, ingeniería de características, entrenamiento y evaluación de modelos).

## Metodología

1. **Análisis Exploratorio y Limpieza (EDA):** Revisión de valores faltantes, distribución de clases y análisis de variables.
2. **Preprocesamiento:** Codificación de variables categóricas, escalado y prevención de filtrado de datos mediante pipelines.
3. **Modelado y Evaluación:** Entrenamiento y ajuste de hiperparámetros de distintos clasificadores binarios, comparados mediante validación cruzada y métricas de clasificación (ROC-AUC, F1-score, Precision, Recall).

## Ejecución en Google Colab

Los notebooks pueden abrirse directamente desde GitHub usando la extensión **Open in Colab** o cargándolos desde `Archivo > Abrir notebook > GitHub`.
## Versión del modelo

| Campo | Valor |
|---|---|
| Versión | 1.0.0 |
| Fecha de entrenamiento | 2026-12-02 |
| AUC (prueba) | 0.811 |
| Recall Desertores (prueba) | 0.664 |
| Python | 3.13.18 |
## Ejecutarla en una computadora

```bash
pip install -r requirements.txt
streamlit run app.py
```

Usar Python 3.13.18 (la misma versión con la que se guardó el modelo).

## Publicarla

Repositorio público en GitHub → [share.streamlit.io](https://share.streamlit.io) → *Create app* →
archivo principal `app.py` → en *Advanced settings* elegir Python 3.13.
