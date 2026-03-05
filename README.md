# Credit Card Fraud Detection ML System

An end-to-end Machine Learning project that detects fraudulent credit card transactions using supervised learning and deploys the model as a web API with a simple web interface.

---

## Project Overview

This project builds a machine learning system that predicts whether a credit card transaction is fraudulent.

The model is trained on the well-known credit card fraud dataset containing highly imbalanced data.

The trained model is deployed using Flask and provides a web interface where users can:

- Enter transaction features manually
- Load a random transaction from the dataset
- Get fraud prediction and probability instantly

---

## Dataset

Dataset: Credit Card Fraud Detection Dataset

Dataset characteristics:

- 284,807 transactions
- 492 fraud cases
- Highly imbalanced dataset
- PCA transformed features (V1–V28)

Target variable:

0 → Normal transaction  
1 → Fraud transaction

---

## Features of the Project

- Exploratory Data Analysis (EDA)
- Handling highly imbalanced dataset
- Feature transformation using LogAmount
- Model comparison (Logistic Regression, Random Forest, XGBoost)
- Hyperparameter tuning
- Threshold optimization
- Model serialization using Joblib
- REST API using Flask
- Web interface using HTML, CSS, JavaScript
- Random dataset sampling for demo transactions

---

## Tech Stack

Programming Language

- Python

Machine Learning Libraries

- scikit-learn
- XGBoost
- NumPy
- Pandas

Backend

- Flask

Frontend

- HTML
- CSS
- JavaScript

Model Serialization

- Joblib

---

## Project Structure

fraud-detection-project

data/
creditcard.csv

images/
    LIVE-UI.png

models/
fraud_xgboost_pipeline.pkl

notebooks/
eda.ipynb

templates/
index.html

app.py
README.md
requirements.txt

---

## Model Performance

Evaluation metrics for fraud class:

Precision: 0.94  
Recall: 0.83  
ROC-AUC: 0.99

Confusion Matrix

[[56859     5]  
 [   17    81]]

---

## How the System Works

User Input (Web Interface)  
↓  
Flask API  
↓  
Feature preprocessing  
↓  
XGBoost model prediction  
↓  
Fraud probability returned  
↓  
Displayed on webpage

---

## Running the Project Locally

Clone the repository

git clone <repo-url>

Navigate to project directory

cd fraud-detection-project

Install dependencies

pip install -r requirements.txt

Run the Flask server

python app.py

Open browser

http://127.0.0.1:5000

---

## Web App Preview

![Fraud Detection UI](images/LIVE-UI.png)


## Future Improvements

- Deploy API on AWS EC2
- Add Docker containerization
- Add model monitoring
- Improve UI/UX
- Add authentication for API access

---

## Author

Shruti Patel