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

Adaptive-XAI-False-Alarms/
│
├── data/                  # Dataset
│   ├── raw/               # Raw patient data (continuous vitals, alarms, context info)
│   └── processed/         # Preprocessed and feature-extracted data
│
├── notebooks/             # Jupyter notebooks for EDA and experiments
│   └── EDA.ipynb
│
├── src/                   # Main project code
│   ├── preprocessing.py   # Data cleaning, normalization, feature extraction
│   ├── baseline_models.py # Threshold-based and standard ML classifiers
│   ├── adaptive_model.py  # Adaptive thresholding and deep time-series models
│   ├── explainability.py  # SHAP, LIME, attention-based explanations
│   ├── evaluation.py      # Metrics: FPR, FNR, reduction ratio, lead-time, fidelity
│   └── visualization.py   # Heatmaps, patient-level explanations, baseline comparison
│
├── requirements.txt       # Python packages (numpy, pandas, scikit-learn, torch, shap, lime, matplotlib, seaborn)
└── README.md              # Project description and instructions


