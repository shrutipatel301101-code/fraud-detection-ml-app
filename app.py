from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
import random
app = Flask(__name__)
# Load the trained model
model = joblib.load("models/fraud_xgboost_pipeline.pkl")
df= pd.read_csv("data/creditcard.csv")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/example")
def example():

    row = df.sample(1)
    log_amount = np.log1p(row["Amount"].values[0])
    features = row.drop(columns=["Amount","Class"]).values.flatten().tolist()
    features.append(log_amount)

    return jsonify({
        "features": features
    })

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    # check if features exist
    if "features" not in data:
        return jsonify({"error": "No features provided"}), 400
    
    features= data["features"]

    # check no. of features
    if len(features) != 30:
        return jsonify({"error": "Exactly 30 features are required"}), 400
    
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)[0]
    fraud_probability = model.predict_proba(features)[0][1]
    return jsonify({
        "fraud_prediction" : int(prediction),
        "fraud_probability" : float(fraud_probability)
    })

if __name__ == "__main__":
    app.run(debug=True)