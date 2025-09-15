import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load dataset
file_path = 'stroke_risk_dataset.csv'
df = pd.read_csv(file_path)

# Data Cleaning: Handle missing values (simple imputation for demonstration)
df = df.dropna()  # You can use more advanced imputation if needed

# Encode categorical variables
def encode_categorical(df):
    for col in df.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    return df

df = encode_categorical(df)

# Feature Scaling
scaler = StandardScaler()
feature_cols = [col for col in df.columns if col != 'At Risk (Binary)']
df[feature_cols] = scaler.fit_transform(df[feature_cols])

# Train-Test Split
X = df[feature_cols]
y = df['At Risk (Binary)']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Save preprocessed data for next steps
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

print('Data preprocessing complete. Train and test sets saved.')
