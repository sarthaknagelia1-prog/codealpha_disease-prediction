import os
import pandas as pd
import numpy as np
import joblib

# Configuration mapping saved file boundaries to clinical metrics
MODEL_FILES = {
    "breast_cancer": "breast_cancer_model.pkl",
    "diabetes": "diabetes_model.pkl",
    "heart_disease": "heart_disease_model.pkl"
}

def diagnose_patient(patient_profile):
    """
    Unpacks trained binary model files from the folder, processes raw 
    patient history vectors, and outputs a compiled diagnostic summary.
    """
    print("\n" + "=" * 55)
    print("           PATIENT DIAGNOSTIC SUMMARY REPORT")
    print("=" * 55)

    diagnoses = []

    # --- 1. Diabetes Prediction ---
    if "diabetes" in patient_profile:
        model_path = MODEL_FILES["diabetes"]
        if os.path.exists(model_path):
            # Load the serialized pipeline binary from disk
            pipeline = joblib.load(model_path)
            
            # Map input parameters to match dataset columns accurately
            cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
            patient_df = pd.DataFrame([patient_profile["diabetes"]], columns=cols)

            # Generate prediction bounds
            pred = pipeline.predict(patient_df)[0]
            prob = pipeline.predict_proba(patient_df)[0][1]

            result = "POSITIVE" if pred == 1 else "NEGATIVE"
            print(f"[PANEL] Diabetes Screening     -> {result:<10} | Risk Probability: {prob:.2%}")
            
            if pred == 1:
                diagnoses.append(f"Diabetes Mellitus (Risk Probability: {prob:.2%})")
        else:
            print("[WARNING] Diabetes model binary not found. Please run train_diabetes.py first.")

    # --- 2. Heart Disease Prediction ---
    if "heart_disease" in patient_profile:
        model_path = MODEL_FILES["heart_disease"]
        if os.path.exists(model_path):
            pipeline = joblib.load(model_path)
            
            cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
            patient_df = pd.DataFrame([patient_profile["heart_disease"]], columns=cols)

            pred = pipeline.predict(patient_df)[0]
            prob = pipeline.predict_proba(patient_df)[0][1]

            result = "POSITIVE" if pred == 1 else "NEGATIVE"
            print(f"[PANEL] Heart Disease Screening -> {result:<10} | Risk Probability: {prob:.2%}")
            
            if pred == 1:
                diagnoses.append(f"Cardiovascular Heart Disease (Risk Probability: {prob:.2%})")
        else:
            print("[WARNING] Heart Disease model binary not found. Please run train_heart_disease.py first.")

    # --- 3. Breast Cancer Prediction ---
    if "breast_cancer" in patient_profile:
        model_path = MODEL_FILES["breast_cancer"]
        if os.path.exists(model_path):
            pipeline = joblib.load(model_path)
            
            # Reshape 30 cell core structural numbers to an inference matrix array
            patient_array = np.array(patient_profile["breast_cancer"]).reshape(1, -1)
            
            pred = pipeline.predict(patient_array)[0]
            prob = pipeline.predict_proba(patient_array)[0][1]

            result = "MALIGNANT" if pred == 1 else "BENIGN"
            print(f"[PANEL] Breast Oncology Mass    -> {result:<10} | Malignancy Confidence: {prob:.2%}")
            
            if pred == 1:
                diagnoses.append(f"Malignant Breast Cancer Tumor Tissue (Confidence: {prob:.2%})")
        else:
            print("[WARNING] Breast Cancer model binary not found. Please run train_breast_cancer.py first.")

    # --- FINAL SUMMARY CONGLOMERATION ---
    print("\n" + "-" * 55)
    print("FINAL CLINICAL CONCLUSION SUMMARY:")
    if diagnoses:
        print("Based on machine learning classification models, the patient presents with:")
        for idx, diagnosis in enumerate(diagnoses, 1):
            print(f"  {idx}. {diagnosis}")
    else:
        print("All analyzed diagnostic metrics fall within normal baseline limits.")
    print("=" * 55 + "\n")


# =============================================================================
# PATIENT PROFILE BENCHMARK EVALUATION
# =============================================================================
if __name__ == "__main__":
    
    # Example patient profile history vectors
    # Note: These numbers describe high-risk case indicators for testing purposes
    test_patient_history = {
        # History mapping: [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigree, Age]
        "diabetes": [3, 168, 74, 30, 210, 38.4, 0.537, 48],
        
        # History mapping: [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
        "heart_disease": [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1],
        
        # History mapping: 30 continuous physical dimensions calculated from tumor core samples
        "breast_cancer": [
            17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419,
            0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373,
            0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622,
            0.6656, 0.7119, 0.2654, 0.4601, 0.1189
        ]
    }

    # Execute risk reasoning diagnostic module
    diagnose_patient(test_patient_history)