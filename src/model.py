from dataclasses import dataclass 
from pathlib import Path 
import joblib 
import numpy as np 
from sklearn.linear_model import LinearRegression

MODEL_PATH = Path("model_artifacts/exam_model.pkl")
@dataclass
class ExamModel:
    model: LinearRegression
    @classmethod
    def train(cls, X: np.ndarray, y: np.ndarray):
        reg = LinearRegression()
        reg.fit(X, y)
        return cls(model=reg)
    def predict(self, midterm_score: float) -> float:
        x = np.array([[midterm_score]], dtype=float)
        return float(self.model.predict(x)[0])
    def save(self, path: Path = MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
    @classmethod
    def load(cls, path: Path = MODEL_PATH):
        model = joblib.load(path)
        return cls(model=model)
    