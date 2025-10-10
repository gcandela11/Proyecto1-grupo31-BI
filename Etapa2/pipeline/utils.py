from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import json
import datetime

def evaluate_model(model, X_test, y_test):
    """
    Evalúa un modelo entrenado con varias métricas de clasificación.
    
    Args:
        model: modelo entrenado (pipeline).
        X_test: textos de prueba.
        y_test: etiquetas reales.

    Returns:
        dict con métricas: accuracy, precision, recall, f1-score
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0)
    }

    return metrics

def detailed_report(model, X_test, y_test):
    """
    Genera un reporte detallado de clasificación (por clase).
    """
    y_pred = model.predict(X_test)
    return classification_report(y_test, y_pred, digits=3)

def save_metrics(metrics: dict, path: str = "etapa2/pipeline/metrics.json"):
    """
    Guarda métricas en un archivo JSON con timestamp.
    """
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "metrics": metrics
    }

    try:
        with open(path, "r", encoding="utf-8") as f:
            logs = json.load(f)
    except FileNotFoundError:
        logs = []

    logs.append(log_entry)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=4)

def load_metrics(path: str = "etapa2/pipeline/metrics.json"):
    """
    Carga el historial de métricas desde JSON.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
