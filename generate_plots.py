import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, confusion_matrix
import joblib

# Set aesthetic plot style
plt.style.use('dark_background')
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    'figure.facecolor': '#0f172a',
    'axes.facecolor': '#1e293b',
    'font.family': 'sans-serif',
    'text.color': '#f8fafc',
    'axes.labelcolor': '#cbd5e1',
    'xtick.color': '#94a3b8',
    'ytick.color': '#94a3b8',
    'grid.color': '#334155'
})

def main():
    print("Generating visual plots and exporting model data...")
    
    # 1. Load Data
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    # Train test split for visualization
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Models
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_scaled, y_train)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)

    # Probabilities & Predictions
    lr_probs = log_reg.predict_proba(X_test_scaled)[:, 1]
    rf_probs = rf_model.predict_proba(X_test_scaled)[:, 1]

    lr_preds = log_reg.predict(X_test_scaled)
    rf_preds = rf_model.predict(X_test_scaled)

    # -------------------------------------------------------------
    # Plot 1: ROC Curves
    # -------------------------------------------------------------
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
    auc_lr = auc(fpr_lr, tpr_lr)

    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
    auc_rf = auc(fpr_rf, tpr_rf)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.plot(fpr_lr, tpr_lr, color='#38bdf8', lw=2.5, label=f'Logistic Regression (AUC = {auc_lr:.3f})')
    ax.plot(fpr_rf, tpr_rf, color='#a855f7', lw=2.5, label=f'Random Forest (AUC = {auc_rf:.3f})')
    ax.plot([0, 1], [0, 1], color='#64748b', lw=1.5, linestyle='--', label='Random Chance')
    
    ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold', pad=12, color='#f8fafc')
    ax.set_xlabel('False Positive Rate', fontsize=11, labelpad=8)
    ax.set_ylabel('True Positive Rate', fontsize=11, labelpad=8)
    ax.legend(loc='lower right', frameon=True, facecolor='#1e293b', edgecolor='#334155')
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=200)
    plt.close()
    print("Saved roc_curves.png")

    # -------------------------------------------------------------
    # Plot 2: Confusion Matrices
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    
    cm_lr = confusion_matrix(y_test, lr_preds)
    cm_rf = confusion_matrix(y_test, rf_preds)

    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False,
                xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
    axes[0].set_title('Logistic Regression Confusion Matrix', fontweight='bold', color='#38bdf8')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')

    sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Purples', ax=axes[1], cbar=False,
                xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
    axes[1].set_title('Random Forest Confusion Matrix', fontweight='bold', color='#a855f7')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')

    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=200)
    plt.close()
    print("Saved confusion_matrix.png")

    # -------------------------------------------------------------
    # Plot 3: Top Feature Importances (Random Forest)
    # -------------------------------------------------------------
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]  # Top 10
    top_features = [data.feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    sns.barplot(x=top_importances, y=top_features, palette='magma', ax=ax)
    ax.set_title('Top 10 Clinical Risk Drivers (Feature Importance)', fontweight='bold', pad=12)
    ax.set_xlabel('Relative Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=200)
    plt.close()
    print("Saved feature_importance.png")

    # -------------------------------------------------------------
    # Export Data for Frontend Web Dashboard
    # -------------------------------------------------------------
    frontend_data = {
        "features": list(data.feature_names),
        "means": list(X.mean().values),
        "stds": list(X.std().values),
        "rf_importances": dict(zip(top_features, [float(x) for x in top_importances])),
        "sample_patient": dict(zip(data.feature_names, [float(x) for x in X_test.iloc[0].values]))
    }

    with open('model_data.json', 'w') as f:
        json.dump(frontend_data, f, indent=2)
    print("Saved model_data.json")

    # Save joblib model & scaler
    joblib.dump(rf_model, 'rf_model.joblib')
    joblib.dump(log_reg, 'log_reg_model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    print("Models saved successfully.")

if __name__ == '__main__':
    main()
