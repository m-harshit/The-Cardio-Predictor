# train.py

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

class HeartDiseaseModelTrainer:
    """
    A class to handle the entire training pipeline for the heart disease prediction model.
    """
    def __init__(self, data_path, model_output_dir='artifacts'):
        self.data_path = data_path
        self.model_output_dir = model_output_dir
        self.model = None
        self.scaler = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None

        # Create the artifacts directory if it doesn't exist
        if not os.path.exists(self.model_output_dir):
            os.makedirs(self.model_output_dir)

    def load_data(self):
        """Loads the dataset from the specified path."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print("Data loaded successfully.")
        print(self.df.head())

    def preprocess_data(self):
        """Preprocesses the data: feature engineering, splitting, and scaling."""
        print("\nPreprocessing data...")

        # --- Feature Engineering ---
        # Recreate the 'age_group' feature from our robust pipeline
        bins = [30, 40, 50, 60, 71] # 71 to include age 70
        labels = ['30-39', '40-49', '50-59', '60-70']
        self.df['age_group'] = pd.cut(self.df['age'], bins=bins, labels=labels, right=False)

        # --- Define Features and Target ---
        X = self.df.drop('TenYearCHD', axis=1)
        y = self.df['TenYearCHD']
        self.feature_names = X.columns.tolist()

        # Handle categorical feature for modeling
        X = pd.get_dummies(X, columns=['age_group'], drop_first=True)
        self.feature_names = X.columns.tolist() # Update feature names after one-hot encoding

        # --- Train-Test Split ---
        # Stratify ensures the class distribution is the same in train and test sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Data split into train and test sets. Train shape: {self.X_train.shape}, Test shape: {self.X_test.shape}")

        # --- Scaling ---
        # CRITICAL: Fit scaler on training data ONLY, then transform both
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        print("Data scaled successfully.")

    def train_model(self):
        """Trains the RandomForest model."""
        print("\nTraining the RandomForest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced', # Crucial for imbalanced data
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(self.X_train, self.y_train)
        print("Model training complete.")

    def evaluate_model(self):
        """Evaluates the trained model and prints metrics."""
        print("\nEvaluating model performance...")
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]

        # AUC Score
        auc_score = roc_auc_score(self.y_test, y_pred_proba)
        print(f"Test AUC Score: {auc_score:.4f}")

        # Classification Report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))

        # Feature Importance
        print("\nDisplaying Feature Importance...")
        importances = self.model.feature_importances_
        feature_importance_df = pd.DataFrame({'feature': self.feature_names, 'importance': importances})
        feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False).head(10)

        plt.figure(figsize=(12, 8))
        sns.barplot(x='importance', y='feature', data=feature_importance_df)
        plt.title('Top 10 Feature Importances')
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_output_dir, 'feature_importance.png'))
        print(f"Feature importance plot saved to {self.model_output_dir}/feature_importance.png")
        plt.show()


    def save_artifacts(self):
        """Saves the trained model and scaler to disk."""
        print("\nSaving model artifacts...")
        model_path = os.path.join(self.model_output_dir, 'rf_model.pkl')
        scaler_path = os.path.join(self.model_output_dir, 'scaler.pkl')
        feature_names_path = os.path.join(self.model_output_dir, 'feature_names.pkl')

        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        joblib.dump(self.feature_names, feature_names_path)

        print(f"Model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
        print(f"Feature names saved to {feature_names_path}")

    def run(self):
        """Executes the full training pipeline."""
        self.load_data()
        self.preprocess_data()
        self.train_model()
        self.evaluate_model()
        self.save_artifacts()
        print("\nTraining pipeline completed successfully!")


if __name__ == "__main__":
    # --- Configuration ---
    DATA_FILE_PATH = 'imputed_framingham_data.csv'
    
    # --- Run Training ---
    trainer = HeartDiseaseModelTrainer(data_path=DATA_FILE_PATH)
    trainer.run()