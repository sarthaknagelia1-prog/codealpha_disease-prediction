import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

scaler = StandardScaler()
processed_data = {}

# 1. Preprocess Breast Cancer Dataset
df_cancer = pd.read_csv("data.csv")

# Drop identifier and empty padding columns if they exist
cols_to_drop = [col for col in ['id', 'Unnamed: 32'] if col in df_cancer.columns]
df_cancer = df_cancer.drop(columns=cols_to_drop)

# Map diagnosis targets to binary digits (Malignant=1, Benign=0)
if 'diagnosis' in df_cancer.columns:
    df_cancer['diagnosis'] = df_cancer['diagnosis'].map({'M': 1, 'B': 0})
    X_cancer = df_cancer.drop(columns=['diagnosis'])
    y_cancer = df_cancer['diagnosis']
else:
    X_cancer = df_cancer
    y_cancer = None

# Apply standardization scaling
X_cancer_scaled = pd.DataFrame(scaler.fit_transform(X_cancer), columns=X_cancer.columns)

# Recombine features with target if available
if y_cancer is not None:
    processed_data['breast_cancer'] = pd.concat(
        [X_cancer_scaled, y_cancer.reset_index(drop=True)], axis=1
    )
else:
    processed_data['breast_cancer'] = X_cancer_scaled

# 2. Preprocess Diabetes Dataset
df_diabetes = pd.read_csv("diabetes.csv")

# Replace non-sensical 0 values in clinical measurements with NaN
missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_diabetes[missing_cols] = df_diabetes[missing_cols].replace(0, np.nan)

# Impute missing placeholders with the column's median value
imputer = SimpleImputer(strategy='median')
df_diabetes[missing_cols] = imputer.fit_transform(df_diabetes[missing_cols])

if 'Outcome' in df_diabetes.columns:
    X_diabetes = df_diabetes.drop(columns=['Outcome'])
    y_diabetes = df_diabetes['Outcome']
else:
    X_diabetes = df_diabetes
    y_diabetes = None

# Scale diabetes features
X_diabetes_scaled = pd.DataFrame(scaler.fit_transform(X_diabetes), columns=X_diabetes.columns)

if y_diabetes is not None:
    processed_data['diabetes'] = pd.concat(
        [X_diabetes_scaled, y_diabetes.reset_index(drop=True)], axis=1
    )
else:
    processed_data['diabetes'] = X_diabetes_scaled

# 3. Preprocess Heart Disease Dataset
df_heart = pd.read_csv("heart.csv")

if 'target' in df_heart.columns:
    X_heart = df_heart.drop(columns=['target'])
    y_heart = df_heart['target']
else:
    X_heart = df_heart
    y_heart = None

# Scale heart disease features
X_heart_scaled = pd.DataFrame(scaler.fit_transform(X_heart), columns=X_heart.columns)

if y_heart is not None:
    processed_data['heart_disease'] = pd.concat(
        [X_heart_scaled, y_heart.reset_index(drop=True)], axis=1
    )
else:
    processed_data['heart_disease'] = X_heart_scaled

# Save processed datasets
for name, df in processed_data.items():
    df.to_csv(f"preprocessed_{name}.csv", index=False)