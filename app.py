import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for server environments

from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os

app = Flask(__name__)


# Load the best model from the models directory (update the filename as needed)
MODEL_FILENAME = os.path.join('models', 'RandomForest_best_model.pkl')  # Change to your selected best model
model = joblib.load(MODEL_FILENAME)


# Define the expected features (excluding target and Stroke Risk (%))
EXPECTED_FEATURES = [
    'Chest Pain',
    'Shortness of Breath',
    'Irregular Heartbeat',
    'Fatigue & Weakness',
    'Dizziness',
    'Swelling (Edema)',
    'Pain in Neck/Jaw/Shoulder/Back',
    'Excessive Sweating',
    'Persistent Cough',
    'Nausea/Vomiting',
    'High Blood Pressure',
    'Chest Discomfort (Activity)',
    'Cold Hands/Feet',
    'Snoring/Sleep Apnea',
    'Anxiety/Feeling of Doom',
    'Age'
]

def preprocess_input(form_data):
    # Convert Yes/No to 1/0 for binary features, keep Age as float
    processed = {}
    for feature in EXPECTED_FEATURES:
        if feature == 'Age':
            processed[feature] = float(form_data[feature])
        else:
            # Accept 'yes'/'no' (case-insensitive) or 1/0
            val = form_data[feature].strip().lower()
            if val in ['yes', '1']:
                processed[feature] = 1
            else:
                processed[feature] = 0
    df = pd.DataFrame([processed])
    return df[EXPECTED_FEATURES]

def generate_shap_plot(model, X, features):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    plt.figure(figsize=(8, 4))
    shap.summary_plot(shap_values, X, feature_names=features, plot_type="bar", show=False)
    plot_path = os.path.join('static', 'shap_plot.png')
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    return '/' + plot_path

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    shap_plot = None
    if request.method == 'POST':
        form_data = {feature: request.form[feature] for feature in EXPECTED_FEATURES}
        X = preprocess_input(form_data)
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0][1] if hasattr(model, 'predict_proba') else None
        prediction = {'risk': int(pred), 'probability': float(proba) if proba is not None else None}
        # Generate SHAP plot for this input
        shap_plot = generate_shap_plot(model, X, EXPECTED_FEATURES)
    return render_template('index.html', features=EXPECTED_FEATURES, prediction=prediction, shap_plot=shap_plot)

if __name__ == '__main__':
    # Ensure static directory exists
    if not os.path.exists('static'):
        os.makedirs('static')
    app.run(debug=True)
