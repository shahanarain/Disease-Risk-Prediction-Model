import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import warnings

def main():
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore')

    print("==================================================")
    print("      Disease Risk Prediction Model Pipeline      ")
    print("==================================================")

    # 1. Data Loading
    print("\n[1/4] Loading public health dataset (Breast Cancer Wisconsin)...")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features.")
    print(f"Target classes: {data.target_names}")

    # 2. Feature Engineering & Preprocessing
    # We use a scikit-learn Pipeline to ensure scaling is done within the cross-validation 
    # folds to avoid data leakage.
    print("\n[2/4] Setting up preprocessing steps (StandardScaler)...")
    scaler = StandardScaler()

    # 3. Model Training (Definitions)
    print("\n[3/4] Initializing classification models (Logistic Regression & Random Forest)...")
    
    # Logistic Regression Pipeline
    log_reg_pipeline = Pipeline([
        ('scaler', scaler),
        ('model', LogisticRegression(max_iter=1000, random_state=42))
    ])

    # Random Forest Pipeline
    # Random Forest doesn't strictly need scaling, but it doesn't hurt and keeps the pipeline uniform.
    rf_pipeline = Pipeline([
        ('scaler', scaler),
        ('model', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    models = {
        'Logistic Regression': log_reg_pipeline,
        'Random Forest Classifier': rf_pipeline
    }

    # 4. Evaluation (Cross-Validation)
    print("\n[4/4] Evaluating models using 5-fold Stratified Cross-Validation...")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

    for name, model in models.items():
        print(f"\n--- Evaluating {name} ---")
        
        cv_results = cross_validate(
            model, X, y, cv=cv, scoring=scoring_metrics, n_jobs=-1
        )
        
        # Calculate mean scores
        mean_accuracy = np.mean(cv_results['test_accuracy'])
        mean_precision = np.mean(cv_results['test_precision'])
        mean_recall = np.mean(cv_results['test_recall'])
        mean_f1 = np.mean(cv_results['test_f1'])
        mean_roc_auc = np.mean(cv_results['test_roc_auc'])

        print(f"Accuracy:  {mean_accuracy:.4f}")
        print(f"Precision: {mean_precision:.4f}")
        print(f"Recall:    {mean_recall:.4f}")
        print(f"F1-Score:  {mean_f1:.4f}")
        print(f"ROC-AUC:   {mean_roc_auc:.4f}")

    print("\nPipeline execution complete.")
    print("==================================================")

if __name__ == '__main__':
    main()
