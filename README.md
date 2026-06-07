# Heart Disease Prediction System

Production-ready Streamlit application for heart disease risk prediction, analytics, data profiling, and decision-tree model performance monitoring.

## Project Files

```text
Heart Disease Prediction System/
├── app.py
├── requirements.txt
├── README.md
├── heart.csv
├── optimized_decision_tree_model.pkl
└── decision_tree_project.ipynb
```

## Setup

```bash
python3 -m pip install -r requirements.txt
streamlit run app.py
```

## Pages

- Home: healthcare SaaS dashboard overview, KPI metrics, highlights, and technology stack.
- Prediction: patient input form, decision-tree prediction, probability view, confidence score, risk meter, recommendations, and downloadable report.
- Analytics Dashboard: Plotly charts for distributions, category analysis, scatter plots, line trends, and correlation heatmap.
- Data Insights: dataset shape, missing values, duplicate records, data types, statistical summary, class balance, and IQR outlier analysis.
- Model Performance: accuracy, precision, recall, F1 score, ROC AUC, ROC curve, confusion matrix, and feature importance.
- About Project: artifact details, feature definitions, model notes, deployment command, and healthcare disclaimer.

## Model

- Algorithm: Decision Tree Classifier
- Model artifact: `optimized_decision_tree_model.pkl`
- Required model compatibility: `scikit-learn==1.6.1`
- Target: `target`
- Positive class: `1`, interpreted as heart disease risk detected
- Negative class: `0`, interpreted as no heart disease risk detected
- Evaluation split: `test_size=0.2`, `random_state=42`

## Input Features

| Feature | Description |
| --- | --- |
| age | Patient age in years |
| sex | Biological sex encoded as 0 or 1 |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar greater than 120 mg/dl |
| restecg | Resting electrocardiographic result |
| thalach | Maximum heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression induced by exercise relative to rest |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels colored by fluoroscopy |
| thal | Thalassemia status |

## Deployment Notes

Keep `heart.csv` and `optimized_decision_tree_model.pkl` in the same directory as `app.py`. The application loads both artifacts at runtime and aligns prediction inputs to the model feature order before inference.

## Healthcare Disclaimer

This application is for educational and decision-support use only. It is not a medical device, diagnostic system, or substitute for qualified clinical judgment.

# Heart Disease Prediction System

An end-to-end Machine Learning application for predicting heart disease risk using clinical patient data. The project combines data analysis, predictive modeling, interactive visualizations, and a Streamlit-based web application to assist in healthcare risk assessment.

## Overview

This system uses a trained Decision Tree Classifier to analyze patient health parameters and predict the likelihood of heart disease. The application provides real-time predictions, analytics dashboards, model performance evaluation, and data exploration tools.

## Features

- Heart Disease Risk Prediction
- Interactive Streamlit Web Application
- Clinical Data Analytics Dashboard
- Model Performance Evaluation
- Feature Importance Analysis
- Correlation Heatmaps and Visualizations
- Downloadable Prediction Reports
- Responsive and User-Friendly Interface

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn
- Pickle

## Machine Learning Model

- Algorithm: Decision Tree Classifier
- Target Variable: target
- Evaluation Metrics:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC

## Dataset Features

| Feature | Description |
|----------|-------------|
| age | Age of patient |
| sex | Gender of patient |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression value |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels |
| thal | Thalassemia status |

## Project Structure

```text
Heart-Disease-Prediction-System/
├── app.py
├── heart.csv
├── optimized_decision_tree_model.pkl
├── decision_tree_project.ipynb
├── requirements.txt
├── runtime.txt
├── README.md
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Run Application

```bash
streamlit run app.py
```

## Application Modules

### Home
Provides project overview, healthcare KPIs, and system information.

### Prediction
Allows users to enter patient information and obtain heart disease risk predictions.

### Analytics Dashboard
Displays interactive charts, distributions, correlations, and patient trends.

### Data Insights
Provides dataset profiling, statistical summaries, missing value analysis, and outlier detection.

### Model Performance
Shows confusion matrix, ROC curve, feature importance, and evaluation metrics.

### About Project
Contains project documentation, model details, and deployment information.

## Results

The application predicts whether a patient is at risk of heart disease based on clinical indicators and provides confidence scores and recommendations through an interactive dashboard.

## Disclaimer

This project is intended for educational and research purposes only. Predictions generated by the model should not be considered medical advice or a substitute for professional healthcare diagnosis.
# 🫀 Heart Disease Prediction System

## Enterprise Healthcare Analytics & Machine Learning Platform

A production-ready Machine Learning application that predicts the likelihood of heart disease using clinical patient data. The platform combines predictive analytics, healthcare intelligence, interactive visualizations, and real-time risk assessment through a modern Streamlit web application.

---

## Executive Summary

Heart disease is one of the leading causes of mortality worldwide. Early detection of high-risk patients can significantly improve treatment outcomes and preventive healthcare strategies.

This project leverages Machine Learning to analyze patient clinical parameters and generate predictive insights that support healthcare decision-making. The application transforms raw medical data into actionable intelligence through analytics dashboards, risk prediction, model evaluation, and visual reporting.

---

## Key Features

### Machine Learning Prediction Engine
- Heart disease risk prediction using Decision Tree Classification
- Real-time patient risk assessment
- Probability-based prediction scores
- Confidence score calculation
- Automated clinical recommendations

### Healthcare Analytics Dashboard
- Population-level risk analysis
- Patient trend monitoring
- Correlation heatmaps
- Risk distribution visualizations
- Interactive clinical insights

### Data Intelligence
- Statistical data profiling
- Missing value analysis
- Duplicate record detection
- Outlier identification using IQR analysis
- Dataset quality assessment

### Model Evaluation
- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- ROC-AUC Analysis
- Confusion Matrix Visualization
- Feature Importance Analysis

---

## Business Problem

Healthcare institutions generate large amounts of clinical data every day. Identifying patients at elevated cardiovascular risk through manual assessment can be time-consuming and inconsistent.

This project demonstrates how Machine Learning can support healthcare professionals by:

- Improving early risk identification
- Supporting preventive healthcare initiatives
- Enhancing data-driven decision making
- Reducing manual assessment effort
- Providing actionable patient insights

---

## Solution Architecture

```text
Patient Clinical Data
          │
          ▼
 Data Validation & Processing
          │
          ▼
 Decision Tree Classifier
          │
          ▼
 Risk Prediction Engine
          │
          ▼
 Analytics Dashboard
          │
          ▼
 Clinical Insights & Reports
```

---

## Technology Stack

| Layer | Technology |
|---------|------------|
| Programming Language | Python |
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-Learn |
| Visualization | Plotly |
| Model Storage | Pickle |
| Development Environment | Jupyter Notebook |
| Version Control | Git & GitHub |

---

## Machine Learning Pipeline

### Algorithm
- Decision Tree Classifier

### Problem Type
- Binary Classification

### Validation Strategy
- Train-Test Split (80:20)
- Random State = 42

### Target Variable

| Value | Meaning |
|---------|---------|
| 0 | No Heart Disease Risk |
| 1 | Heart Disease Risk Detected |

---

## Dataset Features

| Feature | Description |
|----------|-------------|
| age | Age of patient |
| sex | Biological sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol level |
| fbs | Fasting blood sugar |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression value |
| slope | ST segment slope |
| ca | Number of major vessels |
| thal | Thalassemia status |

---

## Application Modules

### Home Dashboard
Project overview, healthcare KPIs, technology stack, and system highlights.

### Prediction Center
Real-time heart disease risk prediction using patient clinical parameters.

### Analytics Dashboard
Interactive charts, risk distributions, correlations, trends, and cohort analysis.

### Data Insights
Dataset profiling, statistical summaries, class balance analysis, and outlier detection.

### Model Performance
ROC Curve, Confusion Matrix, Accuracy, Precision, Recall, F1 Score, and Feature Importance.

### About Project
Technical documentation, deployment instructions, model details, and system architecture.

---

## Project Structure

```text
Heart-Disease-Prediction-System/
├── app.py
├── heart.csv
├── optimized_decision_tree_model.pkl
├── decision_tree_project.ipynb
├── requirements.txt
├── runtime.txt
├── README.md
└── .gitignore
```

---

## Installation

```bash
pip install -r requirements.txt
```

## Run Application

```bash
streamlit run app.py
```

---

## Future Enhancements

- Random Forest Integration
- XGBoost Implementation
- Deep Learning Models
- Cloud Deployment
- REST API Development
- Electronic Health Record Integration
- Real-Time Healthcare Monitoring

---

## Disclaimer

This project is developed for educational, research, and portfolio purposes. Predictions generated by the model are not medical diagnoses and should not replace professional healthcare consultation.

---

## Author

Machine Learning & Healthcare Analytics Project demonstrating predictive modeling, data analysis, interactive dashboard development, model evaluation, and end-to-end deployment using Python, Streamlit, and Scikit-Learn.