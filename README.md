# The Cardio Predictor: Heart Health Early Warning System

## 1. Problem Statement

Cardiovascular diseases are a leading cause of mortality worldwide. Early identification of individuals at high risk is crucial for preventative care and lifestyle intervention.

The goal of this project is to build a **machine learning model** that predicts the **10-year risk of developing coronary heart disease (CHD)** for a patient based on their demographic, behavioral, and clinical data.

This system is intended to serve as a **decision-support tool** for healthcare professionals, providing a quantifiable risk score to aid in patient counseling and early treatment strategies.

---

## 2. Dataset Overview

The project utilizes the **Framingham Heart Study Dataset**, a renowned longitudinal study instrumental in understanding cardiovascular risk factors.

The dataset contains 15 features and one binary target variable (`TenYearCHD`).

### Dataset Features

| Category | Column Name | Description |
| :--- | :--- | :--- |
| **Demographics** | `male` | 0 = Female; 1 = Male |
| | `age` | Age of the patient in years |
| **Behavioral** | `currentSmoker` | 0 = Non-smoker; 1 = Current smoker |
| | `cigsPerDay` | Number of cigarettes smoked per day |
| **Medical History** | `BPMeds` | 0 = Not on blood pressure medication; 1 = On BP medication |
| | `prevalentStroke` | 0 = No history; 1 = History of stroke |
| | `prevalentHyp` | 0 = No history; 1 = History of hypertension |
| | `diabetes` | 0 = No diabetes; 1 = Has diabetes |
| **Clinical Measurements** | `totChol` | Total cholesterol level (mg/dL) |
| | `sysBP` | Systolic blood pressure (mmHg) |
| | `diaBP` | Diastolic blood pressure (mmHg) |
| | `BMI` | Body Mass Index (weight in kg/(height in m)²) |
| | `heartRate` | Heart rate (beats per minute) |
| | `glucose` | Blood glucose level (mg/dL) |
| **Target Variable** | **`TenYearCHD`** | **0 = Did not develop CHD; 1 = Developed CHD within 10 years** |

---

## 3. Methodology & Model Pipeline

The project follows a rigorous machine learning pipeline to ensure a robust and reliable model.

### Data Preparation

* **Missing Value Imputation**: Instead of dropping rows, we used **`IterativeImputer`** to intelligently fill missing values based on relationships between other features, preserving all data points.
* **Outlier Handling**: Extreme clinical values were **capped using Winsorizing** to prevent them from disproportionately influencing the model.
* **Feature Engineering**: An `age_group` categorical feature was created to help the model capture non-linear age-related risks.

### Training & Evaluation

* **Data Splitting & Scaling**: The data was split (80/20 train/test) with **stratification** to maintain the original class imbalance. All numerical features were scaled using **`StandardScaler`** (fit **only** on training data).
* **Model Training**: A **`RandomForestClassifier`** was chosen for its robustness. We used **`class_weight='balanced'`** to specifically address the significant class imbalance in the target variable.
* **Evaluation**: The model was primarily evaluated using the **AUC-ROC Score**, along with **Precision** and **Recall**, as standard Accuracy is misleading for this highly imbalanced problem.

---

## 4. Installation & Usage

### Requirements

This project uses standard Python data science libraries. You can install all dependencies using the provided `requirements.txt` file.

### How to Run the Project

Follow these steps to train the model and run inference.

> **Prerequisite**: Ensure you have the preprocessed dataset file `imputed_framingham_data.csv` in the root directory of the project.

| Step | Command | Description |
| :--- | :--- | :--- |
| **1. Install Dependencies** | `pip install -r requirements.txt` | Installs all required libraries (pandas, scikit-learn, etc.). |
| **2. Run the Main Script** | `python train_model.py` | Loads data, preprocesses it, trains the Random Forest model, and saves the trained model (`rf_model.joblib`) and scaler (`scaler.joblib`). |
| **3. Run Inference** | `python predict_risk.py` | *Runs the trained model* on the test data to generate risk scores and save the evaluation metrics. |