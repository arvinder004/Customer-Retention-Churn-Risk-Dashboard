# 📊 Customer Retention & Churn Risk Dashboard

> **A "Full-Stack" Data Science application that translates Machine Learning predictions into actionable business insights.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-retention-churn-risk-dashboard.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.9-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Status](https://img.shields.io/badge/Status-Deployed-success)

## 🔗 Live Demo
👉 **[Click here to view the Interactive Dashboard](https://customer-retention-churn-risk-dashboard.streamlit.app/)**

## 📖 Executive Summary
Predicting customer churn is common, but **preventing** it requires actionable data. This project goes beyond standard classification metrics (Accuracy/F1-Score) to provide a **decision-support tool** for Account Managers.

It identifies high-value customers at risk of leaving and provides an interactive interface to simulate retention strategies (e.g., "If we lower the price by $10, will this customer stay?").

## 🚀 Key Features

*   **💰 Business-Centric Metrics:** The dashboard prioritizes "Revenue at Risk" ($) over raw technical scores.
*   **🧠 Explainable AI (XAI):** Uses **SHAP (SHapley Additive exPlanations)** to generate waterfall plots, explaining *why* a specific customer is flagged (e.g., "Fiber Optic service" vs. "Month-to-Month contract").
*   **🎛️ What-If Simulation:** A real-time scenario planner allowing managers to adjust pricing and contract tenure to see how the Churn Probability updates dynamically.
*   **🏗️ Production-Grade Architecture:** 
    *   **Training:** Modularized ETL and training pipelines tracked via **MLflow**.
    *   **Inference:** Decoupled serving layer using **Streamlit** reading standardized model artifacts.

## 🛠️ Tech Stack

*   **Language:** Python 3.9
*   **Frontend:** Streamlit
*   **Machine Learning:** XGBoost (Classification), Scikit-Learn
*   **Interpretability:** SHAP
*   **Tracking & Ops:** MLflow (Experiment tracking)
*   **Data Manipulation:** Pandas, NumPy

## 📂 Project Structure

The project follows a modular Machine Learning engineering structure:

```text
churn_project/
│
├── src/                   # Source code for Data Science logic
│   ├── __init__.py
│   ├── data_loader.py     # ETL: Loads, cleans, and encodes data
│   └── train_model.py     # Training pipeline + MLflow logging
│
├── app.py                 # The Streamlit Dashboard (Inference Layer)
├── final_model.json       # Production model artifact (XGBoost)
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation