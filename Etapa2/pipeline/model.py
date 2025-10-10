import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

class TextPipeline:
    def __init__(self):
        # Vectorización + Modelo Random Forest
        self.pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(stop_words="spanish")),
            ("classifier", RandomForestClassifier(
                n_estimators=200,   # número de árboles
                max_depth=None,    # puedes ajustarlo si quieres
                random_state=42
            ))
        ])

    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def save(self, path="etapa2/pipeline/model.pkl"):
        joblib.dump(self.pipeline, path)

    def load(self, path="etapa2/pipeline/model.pkl"):
        self.pipeline = joblib.load(path)
