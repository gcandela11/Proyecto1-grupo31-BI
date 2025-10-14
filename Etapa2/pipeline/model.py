
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

# 👇 Nuevo: stopwords en español vía stopwordsiso
from stopwordsiso import stopwords as sw
spanish_stopwords = list(sw("es"))  # set -> list

class TextPipeline:
    def __init__(self):
        # Vectorización + Modelo Random Forest
        self.pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(
                stop_words=spanish_stopwords   # ✅ antes: "spanish"
            )),
            ("classifier", RandomForestClassifier(
                n_estimators=200,   # número de árboles
                max_depth=None,     # puedes ajustarlo si quieres
                random_state=42
            ))
        ])

    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def save(self, path="Etapa2/pipeline/model.pkl"):
        joblib.dump(self.pipeline, path)

    def load(self, path="Etapa2/pipeline/model.pkl"):
        self.pipeline = joblib.load(path)

