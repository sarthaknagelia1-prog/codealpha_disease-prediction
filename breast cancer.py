import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# Define dataset metadata
FILE_NAME = "preprocessed_breast_cancer.csv"
TARGET_COL = "diagnosis"
OUTPUT_PICKLE = "breast_cancer_model.pkl"

# Hyperparameter spaces for cross-validation search
PARAM_GRIDS = {
    "Logistic Regression": {"classifier__C": [0.1, 1, 10]},
    "Random Forest": {
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [5, 10, None]
    },
    "SVM": {
        "classifier__C": [0.1, 1, 10],
        "classifier__kernel": ["linear", "rbf"]
    },
    "Gradient Boosting": {
        "classifier__n_estimators": [50, 100],
        "classifier__learning_rate": [0.05, 0.1]
    }
}

def main():
    print("=" * 60)
    print("TERMINAL 1: STARTING BREAST CANCER MODEL OPTIMIZATION")
    print("=" * 60)
    
    # Load preprocessed data directly
    df = pd.read_csv(FILE_NAME)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    
    # Stratified split to ensure proper distribution of medical labels
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    
    best_score = -1.0
    best_pipeline = None
    best_model_name = None
    
    # Evaluate each classification architecture
    for name, clf in classifiers.items():
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", clf)
        ])
        
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=PARAM_GRIDS[name],
            cv=3,
            scoring="accuracy",
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        predictions = grid_search.best_estimator_.predict(X_test)
        score = accuracy_score(y_test, predictions)
        
        print(f" -> {name:<19} | Best Params: {grid_search.best_params_} | Test Accuracy: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_pipeline = grid_search.best_estimator_
            best_model_name = name
            
    print("-" * 60)
    print(f"[SUCCESS] Winner for Breast Cancer: {best_model_name} with {best_score:.4f} accuracy")
    
    # Serialize the winning configuration to disk
    joblib.dump(best_pipeline, OUTPUT_PICKLE)
    print(f"[DISK WRITE] Model binary successfully saved to: '{OUTPUT_PICKLE}'")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()