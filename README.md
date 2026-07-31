# 🩺 Disease Risk Prediction Model (MedRisk AI Platform)

An end-to-end Machine Learning pipeline and interactive Web Dashboard designed to predict chronic disease risk using public health datasets, feature engineering, and cross-validated ensemble models.

![ROC Curves](roc_curves.png)

---

## 🌟 Key Features

- **Classification Models**: Trained and evaluated Logistic Regression and Random Forest Classifiers using 5-Fold Stratified Cross-Validation.
- **Feature Engineering**: Built-in standardization (`StandardScaler`) within scikit-learn pipelines to prevent cross-validation data leakage.
- **High Performance**:
  - **Logistic Regression**: 97.37% Accuracy | 99.16% Recall | **0.9953 ROC-AUC**
  - **Random Forest**: 95.61% Accuracy | 96.51% Precision | **0.9885 ROC-AUC**
- **Interactive Web Dashboard**: Modern dark-mode web application featuring:
  - Patient Risk Simulator with interactive biomarker sliders.
  - Real-time probability meter and diagnostic classification.
  - Model comparison radar chart and detailed metrics table.
- **Visual Analytics Reports**: Automatically exports publication-ready plot charts (`roc_curves.png`, `confusion_matrix.png`, `feature_importance.png`).

---

## 📸 Visualizations

### Confusion Matrices
![Confusion Matrix Heatmaps](confusion_matrix.png)

### Top Clinical Risk Indicators
![Feature Importance](feature_importance.png)

---

## 🚀 Getting Started

### 1. Prerequisites & Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/shahanarain/Disease-Risk-Prediction-Model.git
cd Disease-Risk-Prediction-Model
pip install -r requirements.txt
```

### 2. Run the Machine Learning Pipeline (CLI)
Execute the cross-validated pipeline script:
```bash
python disease_risk_model.py
```

### 3. Generate Visual Metric Reports
Generate and export high-res metric plots:
```bash
python generate_plots.py
```

### 4. Launch the Web Dashboard
Serve locally and open in your browser:
```bash
python -m http.server 8000
```
Then visit `http://localhost:8000` in your web browser.

---

## 📁 Repository Structure

```text
├── disease_risk_model.py  # Core 5-fold Stratified CV evaluation script
├── generate_plots.py      # Plot generator script (ROC, Confusion Matrix, Feature Importance)
├── index.html             # Interactive Web Dashboard UI
├── style.css              # Custom modern styling (glassmorphism & dark theme)
├── app.js                 # Frontend interactive logic & Chart.js setup
├── requirements.txt       # Python package dependencies
├── roc_curves.png         # Exported ROC curve plot
├── confusion_matrix.png   # Exported confusion matrix heatmaps
└── feature_importance.png # Exported top risk factors bar chart
```

---

## 📜 License
MIT License
