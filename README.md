---
title: Telco Churn Predictor
emoji: 📡
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: "5.29.0"
app_file: app.py
pinned: false
---

# Telco Customer Churn Predictor

Εφαρμογή πρόβλεψης αποχώρησης πελατών τηλεπικοινωνιακής εταιρείας.

## Dataset
- **Πηγή:** [Telco Customer Churn - IBM Sample Data](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Άδεια:** Community Data License Agreement – Sharing – Version 1.0

## Μοντέλο
Logistic Regression (v1) — επιλέχθηκε βάσει υψηλότερου F1-Score (0.637)
σε ανισόρροπο dataset (73% παραμονή / 27% αποχώρηση).

## Tabs
- 📊 EDA — κατανομή μεταβλητών ανά Churn
- 🏆 Model Card — σύγκριση όλων των μοντέλων
- 🔮 Predict — πρόβλεψη για νέο υποθετικό πελάτη