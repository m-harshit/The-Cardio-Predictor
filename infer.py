# predict.py

import pandas as pd
import numpy as np
import joblib
import os

class HeartRiskPredictor:
    """
    A class to load a trained model and predict heart disease risk for new patients.
    """
    def __init__(self, model_dir='artifacts'):
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.load_artifacts()

    def load_artifacts(self):
        """Loads the model, scaler, and feature names from the specified directory."""
        try:
            model_path = os.path.join(self.model_dir, 'rf_model.pkl')
            scaler_path = os.path.join(self.model_dir, 'scaler.pkl')
            feature_names_path = os.path.join(self.model_dir, 'feature_names.pkl')

            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.feature_names = joblib.load(feature_names_path)
            print("Artifacts loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error: Make sure you have run train.py first and the artifacts directory exists. {e}")
            raise

    def _preprocess_input(self, patient_data: dict):
        """Internal method to preprocess a single patient's data."""
        # Convert dictionary to DataFrame
        df = pd.DataFrame([patient_data])

        # --- Feature Engineering (must match training) ---
        bins = [30, 40, 50, 60, 71]
        labels = ['30-39', '40-49', '50-59', '60-70']
        df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
        
        # Ensure all one-hot encoded columns are present, even if the patient's data doesn't create them
        df = pd.get_dummies(df, columns=['age_group'], drop_first=True)
        
        # Align with training feature names: add missing columns with 0, remove extra ones
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names] # Reorder columns to match training order

        # --- Scaling (using the LOADED scaler) ---
        scaled_data = self.scaler.transform(df)
        return scaled_data

    def predict_risk(self, patient_data: dict):
        """
        Predicts the 10-year CHD risk for a given patient.

        Args:
            patient_data (dict): A dictionary with patient features.

        Returns:
            float: The risk probability as a percentage.
        """
        try:
            processed_data = self._preprocess_input(patient_data)
            
            # Get probability for the positive class (CHD)
            risk_probability = self.model.predict_proba(processed_data)[:, 1][0]
            
            return risk_probability * 100  # Return as a percentage
        except Exception as e:
            print(f"An error occurred during prediction: {e}")
            return None

    def get_feature_importance(self):
        """Returns the overall feature importances from the trained model."""
        if self.model:
            importances = self.model.feature_importances_
            feature_importance_df = pd.DataFrame({'feature': self.feature_names, 'importance': importances})
            return feature_importance_df.sort_values(by='importance', ascending=False)
        return None


# --- Example Usage ---
if __name__ == "__main__":
    # Initialize the predictor
    predictor = HeartRiskPredictor()

    # Example 1: A patient with some risk factors
    patient_1 = {
        'male': 1, 'age': 65, 'education': 2.0, 'currentSmoker': 1,
        'cigsPerDay': 20.0, 'BPMeds': 0.0, 'prevalentStroke': 0,
        'prevalentHyp': 1, 'diabetes': 0, 'totChol': 250.0,
        'sysBP': 150.0, 'diaBP': 95.0, 'BMI': 28.0, 'heartRate': 80.0, 'glucose': 90.0
    }

    # Example 2: A lower-risk patient
    patient_2 = {
        'male': 0, 'age': 40, 'education': 3.0, 'currentSmoker': 0,
        'cigsPerDay': 0.0, 'BPMeds': 0.0, 'prevalentStroke': 0,
        'prevalentHyp': 0, 'diabetes': 0, 'totChol': 200.0,
        'sysBP': 115.0, 'diaBP': 75.0, 'BMI': 22.0, 'heartRate': 70.0, 'glucose': 75.0
    }
    
    # Predict risks
    risk_1 = predictor.predict_risk(patient_1)
    risk_2 = predictor.predict_risk(patient_2)

    print(f"\n--- Patient 1 Risk Assessment ---")
    if risk_1 is not None:
        print(f"Estimated 10-year CHD Risk: {risk_1:.2f}%")
    
    print(f"\n--- Patient 2 Risk Assessment ---")
    if risk_2 is not None:
        print(f"Estimated 10-year CHD Risk: {risk_2:.2f}%")

    # Display top risk factors for the dashboard
    print("\n--- Top Overall Risk Factors (for Dashboard) ---")
    importance_df = predictor.get_feature_importance()
    print(importance_df.head())