# Adaptive XAI System for Reducing False Alarms in Patient Monitoring

This repository implements an **adaptive explainable AI system** designed to reduce false alarms in patient monitoring systems. It combines anomaly detection techniques, machine learning classifiers, and adaptive thresholding to minimize alarm fatigue while ensuring patient safety. The system provides clear explanations for each alarm decision.

## Features
- **Baseline Models:** Threshold-based and standard ML classifiers
- **Adaptive Alarm Model:** Patient-specific tuning, ensemble/deep time-series models
- **Explainability:** SHAP, LIME, and attention-based explanations for each alarm
- **Evaluation:** FPR, FNR, reduction ratio, lead-time, fidelity metrics
- **Visualization:** Heatmaps, patient-level explanations, baseline comparison

## Technologies Used
- Python
- NumPy & Pandas
- Scikit-learn
- PyTorch (LSTM/GRU)
- SHAP & LIME
- Matplotlib & Seaborn

## Project Structure
```text
Adaptive-XAI-False-Alarms/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── EDA.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── baseline_models.py
│   ├── adaptive_model.py
│   ├── explainability.py
│   ├── evaluation.py
│   └── visualization.py
│
├── requirements.txt
└── README.md

