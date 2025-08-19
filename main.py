from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load trained model on startup
model = joblib.load("model.pkl")

# Feature names
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

# Species names from sklearn iris dataset
SPECIES = ["setosa", "versicolor", "virginica"]

# FastAPI app
app = FastAPI(title="Iris Classification API", description="API for Iris flower prediction")

# Input schema
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[input_data.sepal_length,
                              input_data.sepal_width,
                              input_data.petal_length,
                              input_data.petal_width]])
        pred_probs = model.predict_proba(features)[0]
        pred_class = np.argmax(pred_probs)
        return PredictionOutput(
            prediction=SPECIES[pred_class],
            confidence=float(pred_probs[pred_class])
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "classification",
        "features": FEATURES,
        "classes": SPECIES
    }
