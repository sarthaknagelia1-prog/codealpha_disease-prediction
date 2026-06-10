# codealpha_disease-prediction
# Disease Prediction from Medical Data

## 📌 Project Objective
The objective of this project is to predict the possibility of multiple chronic health conditions—specifically **Diabetes**, **Heart Disease**, and **Breast Cancer**—based on clinical patient matrices. By applying robust classification methodologies to structured medical datasets, this repository establishes a complete production pipeline covering unified data engineering, systematic hyperparameter optimization via cross-validation, serialized model deployment, and real-time patient risk profiling.

---

## 📂 Repository Architecture & File Blueprint

The project is structured modularly to strictly separate data transformation, model architecture exploration, and clinical inference testing:

├── data.csv                          # Raw Breast Cancer Wisconsin Dataset
├── heart.csv                         # Raw Heart Disease Dataset
├── diabetes.csv                      # Raw Pima Indians Diabetes Dataset
│
├── disease files preprocessing.py    # Unified ETL Pipeline: handles missing values, mapping, & scaling
│
├── breast cancer.py                  # GridSearch CV & Optimization for Breast Oncology models
├── diabetes.py                       # GridSearch CV & Optimization for Diabetes Mellitus models
├── heart disesa.py                   # GridSearch CV & Optimization for Cardiovascular models
│
├── breast_cancer_model.pkl           # Serialized production pipeline artifact
├── diabetes_model.pkl                # Serialized production pipeline artifact
├── heart_disease_model.pkl           # Serialized production pipeline artifact
│
├── patients.py                       # Mock dictionary tracking patient physiological history
├── patient_report.py                 # Core screening engine displaying diagnostic metrics
└── disease predictor.py              # Legacy monolithic validation module


---

## 🛠️ Data Cleaning & Preprocessing Pipeline
*Executed inside `disease files preprocessing.py`*

Medical data requires rigorous formatting constraints before vectorization to avoid data leakage or biased parameters. The cleaning engine standardizes the inputs via these parameters:

1. **Hidden Null Correction (Clinical Zero Resolution):** In datasets like `diabetes.csv`, unobserved values or skipped clinical assessments are recorded as `0`. Because features such as *Blood Pressure*, *Glucose*, or *BMI* cannot register as zero in a living patient, the system replaces them with `NaN`.
2. **Median Imputation:** Missing values are cleanly handled using a `SimpleImputer(strategy='median')` to maintain uniform variance without wasting sparse data rows.
3. **Target Binarization:** Target indices are aligned to strict classification states:
   * **Breast Cancer (`data.csv`):** Maps categorical fields into numerical arrays (`Malignant` $\rightarrow$ `1`, `Benign` $\rightarrow$ `0`), dropping tracking tags (`id`, `Unnamed: 32`).
   * **Heart Disease (`heart.csv`):** Standardizes presence targets into a binary indicator (`0` or `1`).
4. **Z-score Standardization:** Every standalone dataset feature matrix undergoes normalization via a `StandardScaler`, constraining feature centers to a mathematical mean ($\mu$) of `0` and a standard deviation ($\sigma$) of `1`.

---

## 🧪 Machine Learning Optimization Framework
*Executed inside `breast cancer.py`, `diabetes.py`, and `heart disesa.py`*

The system evaluates four distinct machine learning architectures to select the optimal model for each specific disease context:
* **Logistic Regression:** Serves as a highly interpretable, linear probabilistic baseline.
* **Support Vector Machine (SVM):** Utilizes radial/linear margins to separate complex, non-linear risk borders.
* **Random Forest Classifier:** A bagging ensemble used to stabilize variance and gauge empirical feature importances.
* **Gradient Boosting Classifier:** A boosting ensemble that minimizes residual errors iteratively for high precision.
How to Run the Complete Pipeline
1. Installation Requirements
Ensure all core scientific data frameworks are installed on your machine:

Bash
pip install pandas numpy scikit-learn joblib
2. Run Data Engineering
Generate clean, imputed, and scaled variables across all medical subsets:

Bash
python "disease files preprocessing.py"
3. Run Optimization & Model Generation
Train the optimization algorithms to search for hyperparameter settings and produce your serialized production files (.pkl):

Bash
python "breast cancer.py"
python "diabetes.py"
python "heart disesa.py"
4. Patient Diagnosis Simulation
Test your trained models against patient records to verify system behavior:

Bash
python patient_report.py
