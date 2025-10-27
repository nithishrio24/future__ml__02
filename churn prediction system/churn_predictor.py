"""
Customer Churn Prediction System
Classification model for predicting customer churn
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import joblib
import os

class ChurnPredictor:
    def __init__(self):
        self.models = {}
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.features = None
        self.feature_importance = None
        self.best_model = None
        self.best_model_name = None
        
    def preprocess_data(self, df):
        """
        Preprocess the dataset for model training
        """
        df = df.copy()
        
        # Drop customer ID
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
            
        # Handle missing values
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
        
        # Create target variable
        if 'Churn' in df.columns:
            y = df['Churn'].map({'Yes': 1, 'No': 0, 1: 1, 0: 0}).fillna(df['Churn'])
        else:
            y = df.pop('Churn')
        
        # Get categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Encode categorical variables
        df_encoded = df.copy()
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        
        # Get feature names
        self.features = [col for col in df_encoded.columns if col != 'Churn']
        
        X = df_encoded[self.features]
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """
        Train multiple classification models
        """
        results = {}
        
        # 1. Logistic Regression
        print("Training Logistic Regression...")
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X_train, y_train)
        y_pred_lr = lr.predict(X_test)
        y_proba_lr = lr.predict_proba(X_test)[:, 1]
        
        results['Logistic Regression'] = {
            'model': lr,
            'y_pred': y_pred_lr,
            'y_proba': y_proba_lr
        }
        
        # 2. Random Forest
        print("Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        y_proba_rf = rf.predict_proba(X_test)[:, 1]
        
        results['Random Forest'] = {
            'model': rf,
            'y_pred': y_pred_rf,
            'y_proba': y_proba_rf
        }
        
        # 3. XGBoost
        print("Training XGBoost...")
        xgb_model = xgb.XGBClassifier(random_state=42, n_estimators=100)
        xgb_model.fit(X_train, y_train)
        y_pred_xgb = xgb_model.predict(X_test)
        y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
        
        results['XGBoost'] = {
            'model': xgb_model,
            'y_pred': y_pred_xgb,
            'y_proba': y_proba_xgb
        }
        
        self.models = results
        
        # Evaluate all models
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        
        best_score = 0
        for name, result in results.items():
            y_pred = result['y_pred']
            y_proba = result['y_proba']
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_proba)
            
            print(f"\n{name}:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  ROC-AUC:   {roc_auc:.4f}")
            
            if f1 > best_score:
                best_score = f1
                self.best_model = result['model']
                self.best_model_name = name
                self.feature_importance = self.get_feature_importance(result['model'])
        
        print(f"\n[OK] Best Model: {self.best_model_name} (F1-Score: {best_score:.4f})")
        print("="*60)
        
        return results
    
    def get_feature_importance(self, model):
        """
        Extract feature importance from the model
        """
        try:
            importance = model.feature_importances_
        except:
            importance = np.abs(model.coef_[0])
        
        feature_importance_df = pd.DataFrame({
            'feature': self.features,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance_df
    
    def save_model(self, filename='churn_model.pkl'):
        """
        Save the best model
        """
        if self.best_model:
            joblib.dump({
                'model': self.best_model,
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'features': self.features,
                'model_name': self.best_model_name
            }, filename)
            print(f"\n[OK] Model saved as {filename}")
        else:
            print("No model to save!")
    
    def load_model(self, filename='churn_model.pkl'):
        """
        Load a saved model
        """
        if os.path.exists(filename):
            loaded = joblib.load(filename)
            self.best_model = loaded['model']
            self.scaler = loaded['scaler']
            self.label_encoders = loaded['label_encoders']
            self.features = loaded['features']
            self.best_model_name = loaded['model_name']
            print(f"✓ Model loaded from {filename}")
            return True
        return False
    
    def predict(self, customer_data):
        """
        Predict churn for a single customer
        """
        if not self.best_model:
            raise ValueError("Model not trained or loaded!")
        
        # Preprocess the customer data
        df = pd.DataFrame([customer_data])
        
        # Encode categorical variables
        for col, le in self.label_encoders.items():
            if col in df.columns:
                try:
                    df[col] = le.transform(df[col].astype(str))
                except:
                    # Handle unseen categories
                    df[col] = 0
        
        # Select features in correct order
        X = df[self.features].values
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Predict
        churn_probability = self.best_model.predict_proba(X_scaled)[0][1]
        churn_prediction = int(self.best_model.predict(X_scaled)[0])
        
        return {
            'will_churn': bool(churn_prediction),
            'churn_probability': float(churn_probability),
            'confidence': 'High' if churn_probability > 0.7 or churn_probability < 0.3 else 'Medium'
        }


def main():
    """
    Main function to run the churn prediction pipeline
    """
    print("="*60)
    print("CUSTOMER CHURN PREDICTION SYSTEM")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    if not os.path.exists('customer_churn_data.csv'):
        print("❌ Data file not found. Run generate_data.py first!")
        return
    
    df = pd.read_csv('customer_churn_data.csv')
    print(f"[OK] Loaded {len(df)} customer records")
    
    # Initialize predictor
    predictor = ChurnPredictor()
    
    # Preprocess data
    print("\n2. Preprocessing data...")
    X_train, X_test, y_train, y_test = predictor.preprocess_data(df)
    print(f"[OK] Training set: {len(X_train)} samples")
    print(f"[OK] Test set: {len(X_test)} samples")
    
    # Train models
    print("\n3. Training machine learning models...")
    predictor.train_models(X_train, X_test, y_train, y_test)
    
    # Save model
    print("\n4. Saving model...")
    predictor.save_model()
    
    print("\n[OK] Model training completed successfully!")
    
    # Example prediction
    print("\n5. Example prediction:")
    print("  [Note: Example predictions can be made using the predict() method]")
    print("  Model is ready for production use!")
    
    return predictor


if __name__ == "__main__":
    predictor = main()
