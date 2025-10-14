import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path, text_col="texto", label_col="label", sheet_name=0, header="infer", skiprows=None):
    """
    Carga el dataset desde Excel y detecta columnas de texto/etiqueta aunque
    los encabezados no coincidan exactamente con 'texto' y 'label'.
    - Acepta alias (Texto, ODS, Etiqueta, Clase, Categoria, etc.).
    - Si no encuentra, usa heurística: primera columna de tipo objeto -> texto,
      primera no-objeto o una con nombre parecido a 'ods' -> label.
    """
    # 1) Lee Excel (si tu data está en otra hoja, cambia sheet_name)
    df = pd.read_excel(path, sheet_name=sheet_name, header=header, skiprows=skiprows)

    # 2) Normaliza nombres (sin espacios en extremos y lower para matching)
    orig_cols = list(df.columns)
    norm_cols = [str(c).strip().lower() for c in df.columns]
    cols_map = {norm: orig for norm, orig in zip(norm_cols, orig_cols)}

    # 3) Alias aceptados
    aliases = {
        "texto": ["texto","text","opinion","comentario","mensaje","descripcion","descripción","contenido","review"],
        "label": ["label","etiqueta","ods","clase","categoria","categoría","target","objetivo","y"]
    }

    def resolve(wanted_key):
        wanted = wanted_key.strip().lower()

        # (a) exacto
        if wanted in cols_map:
            return cols_map[wanted]

        # (b) alias exacto
        for cand in aliases.get(wanted, []):
            if cand in cols_map:
                return cols_map[cand]

        # (c) match parcial (por si viene 'etiqueta (ods)' etc.)
        for norm in norm_cols:
            if wanted in norm:
                return cols_map[norm]
            if any(a in norm for a in aliases.get(wanted, [])):
                return cols_map[norm]

        # (d) heurística: si queremos 'texto' -> primera col tipo objeto
        if wanted == "texto":
            for i, dtype in enumerate(df.dtypes):
                if dtype == "O":
                    return orig_cols[i]

        # (e) heurística: si queremos 'label' -> preferir 'ods' si existe; si no, primera NO objeto
        if wanted == "label":
            if "ods" in cols_map:
                return cols_map["ods"]
            for i, dtype in enumerate(df.dtypes):
                if dtype != "O":
                    return orig_cols[i]

        # (f) último recurso: informar columnas disponibles
        raise ValueError(
            f"El archivo debe contener una columna equivalente a '{wanted_key}'. "
            f"Encontradas (originales): {orig_cols}"
        )

    # 4) Resuelve nombres finales a usar
    tcol = resolve(text_col)
    lcol = resolve(label_col)

    # 5) Limpia y devuelve
    X = df[tcol].astype(str).fillna("")
    y = df[lcol]
    return X, y

def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Divide los datos en conjuntos de entrenamiento y prueba.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
