from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Any
import pandas as pd
import os
import numpy as np
import re  

from Etapa2.pipeline.model import TextPipeline
from Etapa2.pipeline.data_prep import load_data, split_data
from Etapa2.pipeline.utils import evaluate_model, save_metrics

app = FastAPI(title="ODS Text Classification API", version="1.0")

# ---------- CORS (igual que antes) ----------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- FRONT ESTÁTICO (solo si existe) ----------
# Tu estructura muestra Etapa2/app/, así que primero probamos esa ruta.
_front_mounted = False
if os.path.isdir("Etapa2/app"):
    app.mount("/app", StaticFiles(directory="Etapa2/app", html=True), name="app")
    _front_mounted = True
elif os.path.isdir("app"):
    app.mount("/app", StaticFiles(directory="app", html=True), name="app")
    _front_mounted = True

# Raíz: si hay front, manda a /app; si no, a /docs (para evitar 404).
@app.get("/")
def root():
    return RedirectResponse(url="/app" if _front_mounted else "/docs")

# ---------- MODELO (igual a tu lógica) ----------
pipeline_path = "Etapa2/pipeline/model.pkl"
tp = TextPipeline()

# Si existe modelo entrenado, cargarlo; si no, entrenar uno nuevo con tus datos (textos/labels)
if os.path.exists(pipeline_path):
    tp.load(pipeline_path)
else:
    try:
        X, y = load_data(
            "Etapa2/data/Datos_etapa2.xlsx",
            text_col="textos",
            label_col="labels",
            header=0
        )
        X_train, X_test, y_train, y_test = split_data(X, y)
        tp.train(X_train, y_train)
        tp.save(pipeline_path)
        print("Modelo entrenado y guardado exitosamente")
    except Exception as e:
        print(f"Error al entrenar el modelo inicial: {str(e)}")
        raise

# ----------------------------
# MODELOS DE REQUEST/RESPONSE
# ----------------------------
class PredictRequest(BaseModel):
    textos: List[str]

class PredictResponse(BaseModel):
    predictions: List[Any]
    probabilities: List[List[float]]

class RetrainRequest(BaseModel):
    textos: List[str]
    labels: List[Any]

class RetrainResponse(BaseModel):
    metrics: dict

# ----------------------------
# ENDPOINTS
# ----------------------------
@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    preds = tp.predict(request.textos)
    probs = tp.predict_proba(request.textos).tolist()
    preds_list = preds.tolist() if hasattr(preds, "tolist") else list(preds)
    return PredictResponse(predictions=preds_list, probabilities=probs)

@app.post("/retrain", response_model=RetrainResponse)
def retrain(request: RetrainRequest):
    # 0) validaciones básicas
    if not request.textos:
        raise HTTPException(status_code=400, detail="Faltan textos.")
    if not request.labels:
        raise HTTPException(status_code=400, detail="Faltan labels.")
    if len(request.textos) != len(request.labels):
        raise HTTPException(status_code=400, detail="textos y labels deben tener la misma longitud.")

    # 1) normaliza labels del front (acepta 4 o 'ODS4', o strings)
    def norm_label(x):
        if x is None:
            return None
        s = str(x).strip()
        if not s:
            return None
        m = re.match(r"^(?:ods\s*)?(\d+)$", s, re.IGNORECASE)  # ODS4 -> 4
        if m:
            return m.group(1)  # como string para unificar (sklearn acepta strings)
        return s  # deja otras clases textuales tal cual

    labels_clean = [norm_label(x) for x in request.labels]
    if any(v is None for v in labels_clean):
        raise HTTPException(status_code=400, detail="Hay etiquetas vacías o inválidas. Usa números (1,3,4) o 'ODS1', 'ODS3', etc.")

    # 2) carga dataset base con nombres reales
    X, Y = load_data(
        "Etapa2/data/Datos_etapa2.xlsx",
        text_col="textos",
        label_col="labels",
        header=0
    )

    # 3) concatena nuevos datos (asegura tipos válidos)
    df_new = pd.DataFrame({"textos": request.textos, "labels": labels_clean})
    df_new["textos"] = df_new["textos"].astype(str).str.strip()
    df_new["labels"] = df_new["labels"].astype(str).str.strip()

    # borra filas vacías si vinieron
    df_new = df_new[(df_new["textos"] != "") & (df_new["labels"] != "")]

    X = pd.concat([X.astype(str), df_new["textos"]], ignore_index=True)
    Y = pd.concat([Y.astype(str), df_new["labels"]], ignore_index=True)

    # 4) split + re-train (aplasta y en string para evitar tipos mixtos)
    X_train, X_test, y_train, y_test = split_data(X, Y)
    y_train = np.ravel(y_train.astype(str))
    y_test = np.ravel(y_test.astype(str))

    tp.train(X_train, y_train)
    tp.save(pipeline_path)

    # 5) métricas
    metrics = evaluate_model(tp.pipeline, X_test, y_test)
    save_metrics(metrics)

    return RetrainResponse(metrics=metrics)