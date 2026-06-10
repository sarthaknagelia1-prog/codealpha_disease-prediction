import os
import pandas as pd
import numpy as np
import joblib

import patients

MODEL_REGISTRY = {
    "breast_cancer": "breast_cancer_model.pkl",
    "diabetes": "diabetes_model.pkl",
    "heart_disease": "heart_disease_model.pkl"
}

FEATURE_COLUMNS = {
    "diabetes": [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
    ],
    "heart_disease": [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ]
}

PANEL_LABELS = {
    "diabetes": ("NEGATIVE", "POSITIVE"),
    "heart_disease": ("NEGATIVE", "POSITIVE"),
    "breast_cancer": ("BENIGN", "MALIGNANT")
}


def load_model(tag):
    model_path = MODEL_REGISTRY[tag]
    if not os.path.exists(model_path):
        print(f"[ALERT] '{model_path}' is missing from the folder path.")
        return None
    return joblib.load(model_path)


def prepare_input(tag, values):
    if tag == "breast_cancer":
        arr = np.array(values, dtype=float)
        return arr.reshape(1, -1)
    return pd.DataFrame([values], columns=FEATURE_COLUMNS[tag])


def predict_with_probability(model, input_data):
    prediction = model.predict(input_data)[0]
    try:
        proba = model.predict_proba(input_data)[0]
        probability = proba[1] if len(proba) > 1 else proba[0]
    except Exception:
        probability = float('nan')
    return prediction, probability


def evaluate_patient_history(patient_data_dict, patient_name="Unknown Patient"):
    print("\n" + "=" * 60)
    print(f" CLINICAL HEALTH REPORT FOR: {patient_name.upper()} ")
    print("=" * 60)

    confirmed_findings = []

    for tag in ["diabetes", "heart_disease", "breast_cancer"]:
        if tag not in patient_data_dict:
            continue

        model = load_model(tag)
        if model is None:
            continue

        input_data = prepare_input(tag, patient_data_dict[tag])
        prediction, probability = predict_with_probability(model, input_data)

        negative_label, positive_label = PANEL_LABELS[tag]
        status = positive_label if prediction == 1 else negative_label
        line_label = {
            "diabetes": "Diabetes Panel",
            "heart_disease": "Heart Disease Panel",
            "breast_cancer": "Breast Oncology"
        }[tag]

        print(f"[SCREENING] {line_label:<20} -> {status:<10} | Risk Probability: {probability:.2%}")

        if prediction == 1:
            finding = {
                "diabetes": "Diabetes Mellitus",
                "heart_disease": "Cardiovascular Disease Risk",
                "breast_cancer": "Malignant Tumor Indicator"
            }[tag]
            confirmed_findings.append(f"{finding} (Probability: {probability:.2%})")

    print("\n" + "-" * 60)
    print("👨‍⚕️ DIAGNOSTIC CONCLUDING SYNTHESIS:")
    if confirmed_findings:
        print("Based on machine learning models, the patient is flagged for:")
        for index, disease in enumerate(confirmed_findings, 1):
            print(f"   {index}. {disease}")
    else:
        print("🎉 Good news! All evaluated screening vectors fall safely within negative bounds.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    evaluate_patient_history(patients.patient_sarthak, patient_name="Sarthak")
    evaluate_patient_history(patients.patient_john_doe, patient_name="John Doe")
