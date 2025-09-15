# Stroke Risk Prediction System

## Project Scope

This project is a machine learning-based web application for predicting stroke risk using clinical and lifestyle features. It aims to assist healthcare professionals and individuals in assessing stroke risk and understanding the contributing factors through explainable AI.

## Features

- Data preprocessing and class balancing (SMOTE)
- Multiple ML models (Random Forest, AdaBoost, CatBoost, Extra Trees)
- Model evaluation with accuracy, precision, recall, F1-score, AUC-ROC, and confusion matrix
- Feature importance analysis
- Explainable AI using SHAP
- User-friendly Flask web app for predictions
- Visualizations and documentation

## Project Structure

```
stroke-system/
│
├── data/
│   └── your_data.csv
│
├── models/
│   └── best_model.pkl
│
├── scripts/
│   ├── data_analysis.py
│   ├── preprocessing.py
│   └── model_training.py
│
├── plots/
│   └── (generated plots and figures)
│
├── docs/
│   ├── documentation.txt
│   └── (additional docs)
│
├── app.py
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── README.md
└── requirements.txt
```

## How to Run

1. **Install dependencies**  
   ```
   pip install -r requirements.txt
   ```

2. **Prepare data**  
   Place your dataset in the `data/` folder.

3. **Train and save the model**  
   Run the scripts in the `scripts/` folder to preprocess data, train models, and save the best model as `models/best_model.pkl`.

4. **Start the web app**  
   ```
   python app.py
   ```
   The app will be available at `http://127.0.0.1:5000/`.

5. **Make predictions**  
   Use the web form to input patient data and receive stroke risk predictions with explainable AI visualizations.

## Notes

- Ensure the model file path in `app.py` matches the new structure:  
  ```python
  model = joblib.load('models/best_model.pkl')
  ```
- Update feature names in the web form and preprocessing logic as needed.
- All documentation and generated plots are stored in their respective folders.

For more details, see `docs/documentation.txt`.# StrokePredict
