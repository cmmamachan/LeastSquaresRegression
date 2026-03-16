from fastapi import FastAPI 
from pydantic import BaseModel 
from src.model import ExamModel, MODEL_PATH

app = FastAPI( title="Exam Score Prediction API", 
              description="Predict final exam score from midterm score using linear regression.", 
              version="1.0.0", 
            )
model = ExamModel.load(MODEL_PATH)
class PredictionRequest(BaseModel): 
    midterm: float
class PredictionResponse(BaseModel): 
    midterm: float 
    predicted_final: float

@app.post("/predict", response_model=PredictionResponse, summary="Predict final score")
def predict(req: PredictionRequest):
    pred = model.predict(req.midterm)
    return PredictionResponse(midterm=req.midterm, predicted_final=pred)