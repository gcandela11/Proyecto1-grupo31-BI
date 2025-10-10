from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from etapa2.pipeline.model import TextPipeline
from etapa2.pipeline.data_prep import load_data, split_data
from etapa2.pipeline.utils import evaluate_model, save_metrics
import pandas as pd
import os

app = FastAPI(title="ODS Text Classification API", version="1.0")

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite todas las origins en desarrollo
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos los métodos
    allow_headers=["*"],  # Permite todas las cabeceras
)

# Inicializar pipeline
pipeline_path = "etapa2/pipeline/model.pkl"
tp = TextPipeline()

# Si existe modelo entrenado, cargarlo
if os.path.exists(pipeline_path):
    tp.load(pipeline_path)
else:
    # Si no existe modelo, entrenar uno nuevo con los datos iniciales
    try:
        X, y = load_data("etapa2/data/Datos_etapa2.xlsx")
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
    predictions: List[str]
    probabilities: List[List[float]]

class RetrainRequest(BaseModel):
    textos: List[str]
    labels: List[str]

class RetrainResponse(BaseModel):
    metrics: dict

# ----------------------------
# ENDPOINTS
# ----------------------------

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Realiza predicciones con el modelo entrenado.
    """
    preds = tp.predict(request.textos)
    probs = tp.predict_proba(request.textos).tolist()
    return PredictResponse(predictions=preds.tolist(), probabilities=probs)


@app.post("/retrain", response_model=RetrainResponse)
def retrain(request: RetrainRequest):
    """
    Reentrena el modelo con nuevos datos y devuelve métricas.
    """
    # Cargar dataset original
    X, y = load_data("etapa2/data/Datos_etapa2.xlsx")

    # Agregar nuevas instancias
    df_new = pd.DataFrame({"texto": request.textos, "label": request.labels})
    X = pd.concat([X, df_new["texto"]])
    y = pd.concat([y, df_new["label"]])

    # Dividir datos
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Reentrenar
    tp.train(X_train, y_train)
    tp.save(pipeline_path)

    # Evaluar
    metrics = evaluate_model(tp.pipeline, X_test, y_test)
    save_metrics(metrics)

    return RetrainResponse(metrics=metrics)
