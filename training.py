# train.py

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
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
        self.df = pd.read_csv(self.data_path, sep=';')
        
        # Normalize column names: strip whitespace
        self.df.columns = self.df.columns.str.strip()
        
        # Validate required columns
        required = ['age', 'cardio']
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise KeyError(f"Missing required columns in {self.data_path}: {missing}. Available columns: {list(self.df.columns)}")
        
        print("Data loaded successfully.")
        print(self.df.head())

    def preprocess_data(self):
        """Preprocesses the data: feature engineering, splitting, and scaling."""
        print("\nPreprocessing data...")

        # --- Feature Engineering ---
        # Recreate the 'age_group' feature from our robust pipeline
        # Expand bins to include ages below 30 and 71+ so we avoid NaNs
        bins = [0, 30, 40, 50, 60, 71, np.inf]
        labels = ['<30', '30-39', '40-49', '50-59', '60-70', '71+']
        self.df['age_group'] = pd.cut(self.df['age'], bins=bins, labels=labels, right=False)

        # --- Define Features and Target ---
        X = self.df.drop('cardio', axis=1)
        y = self.df['cardio']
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
        # --- Apply SMOTE here ---
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        self.X_train, self.y_train = sm.fit_resample(self.X_train, self.y_train)
        print("SMOTE applied. Class balanced.")
        # --- Scaling ---
        # CRITICAL: Fit scaler on training data ONLY, then transform both
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        print("Data scaled successfully.")
        


    def train_model(self):
        """Trains a stacked ensemble model: RandomForest + XGBoost + Logistic Regression."""
        print("\nTraining Stacking Classifier (RandomForest + XGBoost)...")
        print("Creating model...")
        print("Model before training:", self.model)

        # Base models
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        from sklearn.ensemble import StackingClassifier
        from sklearn.linear_model import LogisticRegression

        # Disable multiprocessing (required for Python 3.13 on Windows)
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=1
        )

        xgb = XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.2,
            eval_metric='auc',
            random_state=42,
            n_jobs=1,
            verbosity=1
        )

        # Stacking Ensemble
        self.model = StackingClassifier(
            estimators=[
                ('rf', rf),
                ('xgb', xgb)
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            stack_method='predict_proba',
            passthrough=True,
            n_jobs=1   # CRITICAL FIX
        )

        print("Model created successfully. Starting training...")

        # Train the final stacked model
        self.model.fit(self.X_train, self.y_train)

        print("Model after training:", self.model)
        print("Stacking model training complete!")



    def evaluate_model(self):
        """Evaluates the trained model and prints metrics."""
        print("\nEvaluating model performance...")

        # Predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]

        # AUC Score
        auc_score = roc_auc_score(self.y_test, y_pred_proba)
        print(f"Test AUC Score: {auc_score:.4f}")

        # Classification Report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))

        # Feature Importance from XGBoost inside the StackingClassifier
        print("\nDisplaying Feature Importance (from XGBoost)...")

        # Extract XGBoost base model
        xgb_model = self.model.named_estimators_['xgb']
        importances = xgb_model.feature_importances_

        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        })

        # Top 10 features
        feature_importance_df = feature_importance_df.sort_values(
            by='importance', ascending=False
        ).head(10)

        # Plotting
        plt.figure(figsize=(12, 8))
        sns.barplot(x='importance', y='feature', data=feature_importance_df)
        plt.title('Top 10 Feature Importances (XGBoost)')
        plt.tight_layout()

        # Save plot
        output_path = os.path.join(self.model_output_dir, 'feature_importance.png')
        plt.savefig(output_path)
        print(f"Feature importance plot saved to {output_path}")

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
    def select_top_features(self, k=20):
        """Selects top K features using XGBoost feature importances."""
        print(f"\nSelecting top {k} features using XGBoost...")

        from xgboost import XGBClassifier

        # Temporary XGBoost model for feature ranking
        temp_xgb = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            eval_metric='logloss',
            random_state=42,
            n_jobs=1
        )

        # Fit on training data
        temp_xgb.fit(self.X_train, self.y_train)

        # Get importances
        importances = temp_xgb.feature_importances_

        # Sort by importance
        top_idx = importances.argsort()[::-1][:k]

        # Reduce training and test sets
        self.X_train = self.X_train[:, top_idx]
        self.X_test = self.X_test[:, top_idx]

        # Update feature names
        self.feature_names = [self.feature_names[i] for i in top_idx]

        print(f"Selected top {k} features.")
        print("Top features:", self.feature_names)


    def run(self):
        """Executes the full training pipeline."""
        self.load_data()
        self.preprocess_data()
        self.select_top_features(k=20)
        self.train_model()
        self.evaluate_model()
        self.save_artifacts()
        print("\nTraining pipeline completed successfully!")


if __name__ == "__main__":
    # --- Configuration ---
    DATA_FILE_PATH = 'cardio_train.csv'
    
    # --- Run Training ---
    trainer = HeartDiseaseModelTrainer(data_path=DATA_FILE_PATH)
    trainer.run()