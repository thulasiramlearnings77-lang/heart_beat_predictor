from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import os
from pathlib import Path
import numpy as np

## Initialize a microservice - web service
app = FastAPI(title="Heart Disease Predictor API", description="API for predicting heart disease risk based on patient data", version="1.0")


@app.get("/", include_in_schema=False)
async def root_redirect():
    return RedirectResponse(url="/docs")


# Global variables to hold the model and feature names
model = None
feature_names = None


def load_model_if_needed():
    global model, feature_names

    try:
      if model is not None and feature_names is not None:
        return True

      possible_paths = [
          (Path(__file__).parent / "model" / "heart_disease_model.pkl", Path(__file__).parent / "model" / "features.csv"),
          (Path(__file__).parent.parent / "model" / "heart_disease_model.pkl", Path(__file__).parent.parent / "model" / "features.csv"),
          (Path.cwd() / "model" / "heart_disease_model.pkl", Path.cwd() / "model" / "features.csv")
      ]

      for model_path, features_path in possible_paths:
            print(f"Trying model path: {model_path}")
            print(f"Trying features path: {features_path}")
            if Path(model_path).exists() and Path(features_path).exists():
                try:
                    model = joblib.load(model_path)
                    feature_names = pd.read_csv(features_path)['Feature'].tolist()
                    print(f"Model loaded from {model_path}")
                    return True
                except Exception as e:
                    print(f"Error loading model: {e}")
                    continue
            else:
                print(f"Paths do not exist: {model_path}, {features_path}")
      raise FileNotFoundError("Model file not found in expected locations. Tried: " + "; ".join(str(p[0]) for p in possible_paths))
        
      return False
    except Exception as e:
        print(f"Error loading model: {e}")
        return False    
    

class PatientData(BaseModel):
    name: str
    age: int
    weight: float
    blooddSugar: float
    bloodPressure: float
    smoker: int
    chronic_disease: int
    diabetic: int
    alcoholic: int

@app.post("/predict")
async def predict_heart_disease(patient_data: PatientData):
    try:
        if not load_model_if_needed():
            raise HTTPException(status_code=500, detail="Model could not be loaded. Please check server logs for details.")

        if not model or feature_names is None:
            raise HTTPException(status_code=500, detail="Model or feature names are not loaded correctly.")

        patient_dict = patient_data.model_dump() if hasattr(patient_data, 'model_dump') else patient_data.dict()
        input_data = pd.DataFrame([patient_dict])

        # Ensure features loaded
        if not feature_names:
            raise HTTPException(status_code=500, detail="Feature names not loaded from model files.")

        # Get feature columns in the same order as the model was trained
        missing_cols = [col for col in feature_names if col not in input_data.columns]
        if missing_cols:
            raise HTTPException(status_code=400, detail=f"Missing columns in input data: {', '.join(missing_cols)}")

        X = input_data[feature_names].values

        # Make prediction
        prediction = model.predict(X)
        probability = model.predict_proba(X)[:, 1][0]  # Probability of having heart disease

        risk_level = 'High' if probability > 0.5 else 'Medium' if probability > 0.4 else 'Low'

        return {
            "patient_name": patient_data.name,
            "patient_age": patient_data.age,
            "prediction": int(prediction[0]),
            "probability": float(probability),
            "risk_level": risk_level,
            "final_observation": "Heart Disease" if prediction[0] == 1 else "No Heart Disease"
        }
    except Exception as e:
        print(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail="An error occurred during prediction. Please check server logs for details.")


if __name__ == "__main__":
    import uvicorn
    print("Starting Heart Disease Predictor API on http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")