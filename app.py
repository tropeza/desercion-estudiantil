import json
import time
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import mlflow

st.set_page_config(page_title="Riesgo de abandono estudiantil", page_icon="🎓", layout="centered")
BITACORA = Path("bitacora.csv")

ETIQUETAS = {
    "Age": "Edad", "Gender": "Género", "Family_Income": "Ingreso familiar",
    "Internet_Access": "Acceso a internet", "Study_Hours_per_Day": "Horas de estudio por día",
    "Attendance_Rate": "Asistencia (%)", "Assignment_Delay_Days": "Días de atraso en entregas",
    "Travel_Time_Minutes": "Tiempo de viaje (min)", "Part_Time_Job": "Trabaja medio tiempo",
    "Scholarship": "Tiene beca", "Stress_Index": "Índice de estrés (0-10)",
    "GPA": "Promedio general (GPA)", "Semester_GPA": "Promedio del semestre",
    "CGPA": "Promedio acumulado (CGPA)", "Semester": "Año de cursada",
    "Department": "Departamento", "Parental_Education": "Educación de los padres",
}

# ---------- Carga del modelo y la ficha ----------
@st.cache_resource
def cargar_modelo():
    return mlflow.pyfunc.load_model("model")

@st.cache_data
def cargar_config():
    with open("app_config.json", encoding="utf-8") as f:
        return json.load(f)

modelo = cargar_modelo()
cfg = cargar_config()
UMBRAL = cfg["umbral_alerta"]


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Deja la entrada con las columnas y tipos que espera el modelo."""
    df = df[cfg["columnas"]].copy()
    # La única columna entera: sin vacíos ni decimales (si no, MLflow la rechaza)
    c = "Assignment_Delay_Days"
    df[c] = df[c].fillna(cfg["numericas"][c]["default"]).round().astype("int64")
    return df


def predecir(df: pd.DataFrame, origen: str) -> pd.DataFrame:
    """Predice y registra cada predicción en la bitácora."""
    inicio = time.perf_counter()
    proba = np.asarray(modelo.predict(preparar(df)))[:, 1]
    ms_por_caso = (time.perf_counter() - inicio) * 1000 / len(df)

    resultado = pd.DataFrame({
        "probabilidad": proba.round(4),
        "alerta": (proba >= UMBRAL).astype(int),
    }, index=df.index)

    resumen_cols = ["GPA", "Stress_Index", "Attendance_Rate", "Semester", "Department"]
    bitacora = pd.DataFrame({
        "fecha_hora": datetime.now().isoformat(timespec="seconds"),
        "version_modelo": cfg["version_modelo"],
        "origen": origen,
        "student_id": df["Student_ID"] if "Student_ID" in df.columns else "",
        "resumen_entrada": [json.dumps(r, ensure_ascii=False, default=str)
                            for r in df[resumen_cols].to_dict(orient="records")],
        "probabilidad": resultado["probabilidad"],
        "alerta": resultado["alerta"],
        "tiempo_ms": round(ms_por_caso, 3),
        "runtime": f"python {platform.python_version()}",
    })
    bitacora.to_csv(BITACORA, mode="a", header=not BITACORA.exists(), index=False)
    return resultado


# ---------- Barra lateral: ficha del modelo ----------
with st.sidebar:
    st.header("Ficha del modelo")
    st.write(f"**Versión:** {cfg['version_modelo']}")
    st.write(f"**Entrenado:** {cfg['fecha_entrenamiento']}")
    st.write(f"**Algoritmo:** {cfg['algoritmo']}")
    st.write(f"**Umbral de alerta:** {UMBRAL:.3f} (alerta al {int(cfg['pct_alertas']*100)}% de mayor riesgo)")
    m = cfg["metricas_test"]
    st.write(f"**En evaluación:** detecta el {m['recall_desertores']:.0%} de los desertores; "
             f"el {m['precision_alertas']:.0%} de las alertas son correctas (AUC {m['auc']}).")

st.title("🎓 Riesgo de abandono estudiantil")
st.caption("Herramienta de apoyo para priorizar tutorías. No reemplaza el criterio del equipo de bienestar.")

tab_caso, tab_lote, tab_bitacora = st.tabs(["Un estudiante", "Lote (CSV)", "Bitácora"])

# ---------- Un estudiante ----------
with tab_caso:
    with st.form("form_caso"):
        valores = {}
        col_a, col_b = st.columns(2)
        for i, c in enumerate(cfg["columnas"]):
            destino = col_a if i % 2 == 0 else col_b
            if c in cfg["categoricas"]:
                ops = cfg["categoricas"][c]["opciones"]
                valores[c] = destino.selectbox(ETIQUETAS.get(c, c), ops,
                                               index=ops.index(cfg["categoricas"][c]["default"]))
            else:
                n = cfg["numericas"][c]
                valores[c] = destino.number_input(ETIQUETAS.get(c, c), min_value=n["min"],
                                                  max_value=n["max"], value=n["default"])
        enviado = st.form_submit_button("Predecir")

    if enviado:
        res = predecir(pd.DataFrame([valores]), origen="web-caso")
        p = float(res["probabilidad"].iloc[0])
        if res["alerta"].iloc[0] == 1:
            st.error(f"⚠️ Riesgo alto de abandono: probabilidad {p:.0%}. Se sugiere asignar tutoría.")
        else:
            st.success(f"Riesgo bajo: probabilidad {p:.0%}.")

# ---------- Lote ----------
with tab_lote:
    st.write("Subí un CSV con una fila por estudiante y las mismas columnas que el dataset original.")
    plantilla = pd.DataFrame([{c: (cfg["categoricas"][c]["default"] if c in cfg["categoricas"]
                                  else cfg["numericas"][c]["default"]) for c in cfg["columnas"]}])
    st.download_button("Descargar plantilla", plantilla.to_csv(index=False), "plantilla.csv")

    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        lote = pd.read_csv(archivo)
        faltan = [c for c in cfg["columnas"] if c not in lote.columns]
        if faltan:
            st.error(f"Faltan columnas: {faltan}")
        else:
            try:
                res = predecir(lote, origen="web-lote")
                salida = pd.concat([lote, res], axis=1)
                st.write(f"{len(salida)} estudiantes procesados · {int(res['alerta'].sum())} alertas")
                st.dataframe(salida.sort_values("probabilidad", ascending=False))
                st.download_button("Descargar predicciones", salida.to_csv(index=False), "predicciones.csv")
            except Exception as e:
                st.error(f"El modelo rechazó el archivo: {e}")

# ---------- Bitácora ----------
with tab_bitacora:
    if BITACORA.exists():
        log = pd.read_csv(BITACORA)
        st.write(f"{len(log)} predicciones registradas")
        st.dataframe(log.tail(50))
        st.download_button("Descargar bitácora", log.to_csv(index=False), "bitacora.csv")
    else:
        st.info("Todavía no hay predicciones registradas.")
