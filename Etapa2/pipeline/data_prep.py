import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path: str, text_col: str = "texto", label_col: str = "label"):
    """
    Carga los datos desde un archivo Excel o CSV.
    
    Args:
        path (str): ruta al archivo de datos.
        text_col (str): nombre de la columna con el texto.
        label_col (str): nombre de la columna con la etiqueta.

    Returns:
        X (pd.Series): textos
        y (pd.Series): etiquetas
    """
    if path.endswith(".xlsx"):
        df = pd.read_excel(path)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        raise ValueError("Formato de archivo no soportado. Usa .xlsx o .csv")

    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"El archivo debe contener las columnas '{text_col}' y '{label_col}'")

    return df[text_col], df[label_col]

def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Divide los datos en conjuntos de entrenamiento y prueba.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
