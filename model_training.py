
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from imblearn.over_sampling import SMOTE

# Load preprocessed data (replace with your preprocessing pipeline if needed)
df = pd.read_csv('stroke_risk_dataset.csv')

def preprocess(df):
    # Example preprocessing (customize as needed)
    df = df.copy()
    # Fill missing values for Age
    if 'Age' in df.columns:
        df['Age'] = df['Age'].fillna(df['Age'].median())
    # All other columns are binary (0/1), so no encoding needed
    return df

df = preprocess(df)


# Split features and target
y = df['At Risk (Binary)']
drop_cols = ['At Risk (Binary)']
if 'Stroke Risk (%)' in df.columns:
    drop_cols.append('Stroke Risk (%)')
X = df.drop(drop_cols, axis=1)


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Apply SMOTE to training data
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Define models and hyperparameters
models = {
    'RandomForest': (RandomForestClassifier(random_state=42), {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20]
    }),
    'AdaBoost': (AdaBoostClassifier(random_state=42), {
        'n_estimators': [50, 100],
        'learning_rate': [0.5, 1.0]
    }),
    'CatBoost': (CatBoostClassifier(verbose=0, random_state=42), {
        'iterations': [100, 200],
        'learning_rate': [0.03, 0.1]
    }),
    'ExtraTrees': (ExtraTreesClassifier(random_state=42), {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20]
    })
}

results = {}
best_models = {}


for name, (model, params) in models.items():
    print(f'\nTraining {name}...')
    grid = GridSearchCV(model, params, cv=3, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_train_res, y_train_res)
    best_model = grid.best_estimator_
    best_models[name] = best_model
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:,1] if hasattr(best_model, 'predict_proba') else y_pred
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    # Overfitting check: train score
    train_acc = best_model.score(X_train_res, y_train_res)
    test_acc = acc
    results[name] = {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_test, y_pred, digits=3),
        'train_accuracy': train_acc,
        'test_accuracy': test_acc
    }
    # Plot confusion matrix
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{name} Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(f'{name}_confusion_matrix.png')
    plt.close()
    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.2f})')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{name} ROC Curve')
    plt.legend()
    plt.savefig(f'{name}_roc_curve.png')
    plt.close()
    # Feature importance plot (if available)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(8,4))
        plt.title(f'{name} Feature Importances')
        plt.bar(range(X.shape[1]), importances[indices], align='center')
        plt.xticks(range(X.shape[1]), X.columns[indices], rotation=90)
        plt.tight_layout()
        plt.savefig(f'{name}_feature_importance.png')
        plt.close()
    # Save model
    joblib.dump(best_model, f'{name}_best_model.pkl')
    print(f'{name} metrics:')
    print(results[name]['classification_report'])
    print(f'Train accuracy: {train_acc:.3f}, Test accuracy: {test_acc:.3f}')

# Save results to file
with open('model_results.txt', 'w') as f:
    for name, metrics in results.items():
        f.write(f'\n{name} Results:\n')
        for k, v in metrics.items():
            if k != 'confusion_matrix':
                f.write(f'{k}: {v}\n')

print('All models trained and evaluated. Metrics, confusion matrices, and ROC curves saved.')
