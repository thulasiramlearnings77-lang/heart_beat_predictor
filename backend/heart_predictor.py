import pandas as pd
import numpy as np
import joblib
import os

# Load the trained model
def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model = joblib.load(model_path)
    return model

def predict_heart_disease(model, feature_names, patient_data):
    # Convert patient data to a DataFrame
    if isinstance(patient_data, dict):
        patient_df = pd.DataFrame([patient_data])
    else:
        patient_df = patient_data.copy()

    # Validate if the feature names match
    missing_cols = [col for col in feature_names if col not in patient_df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in patient data: {missing_cols}")

    # Extract features and correctly order them
    X = patient_df[feature_names].values

    # Make Prediction
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]  # Probability of having heart disease

    results = []
    for i, pred in enumerate(predictions):
        result = {
            'patient_name': patient_df.iloc[i].get('name', 'Unknown'),
            'prediction': int(pred),
            'probability': float(probabilities[i]),
            'risk_level': 'High' if probabilities[i] > 0.5 else 'Medium' if probabilities[i] > 0.4 else 'Low'
        }
        results.append(result)
    return results

def display_results(results):
    for result in results:
        print(f"Patient: {result['patient_name']}")
        print(f"  Prediction: {'Heart Disease' if result['prediction'] == 1 else 'No Heart Disease'}")
        print(f"  Probability: {result['probability']:.2f}")
        print(f"  Risk Level: {result['risk_level']}")


def main():    # Load the model and feature names
    model = load_model('./models/heart_disease_model.pkl')
    feature_names = pd.read_csv('./models/features.csv')['Feature'].tolist()

    # Example usage
    sample_data = {
        'name': 'John Doe',
        'age': 45,
        'weight': 70.5,
        'blooddSugar': 120.0,
        'bloodPressure': 140.0,
        'smoker': 1,
        'chronic_disease': 0,
        'diabetic': 0,
        'alcoholic': 1
    }
    
    predictions = predict_heart_disease(model, feature_names, sample_data)
    display_results(predictions)        

# Load the model and feature names
model = load_model('./models/heart_disease_model.pkl')
feature_names = pd.read_csv('./models/features.csv')['Feature'].tolist()

# Load new patient data
df = pd.read_csv("./patients.csv")

if df is not None:

    results = predict_heart_disease(model, feature_names, df)
    display_results(results)


    # Save results to a CSV file
    os.makedirs('results', exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv('./results/predictions.csv', index=False)

if __name__ == "__main__":
    main()