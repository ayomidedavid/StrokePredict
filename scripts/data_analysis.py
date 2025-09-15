import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('stroke_risk_dataset.csv')


# Target variable distribution
plt.figure(figsize=(6,4))
sns.countplot(x='At Risk (Binary)', data=df)
plt.title('Target Distribution: At Risk (Binary)')
plt.xlabel('At Risk (0=No, 1=Yes)')
plt.ylabel('Count')
plt.savefig('target_distribution.png')
plt.close()

# Age distribution
plt.figure(figsize=(8,4))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.savefig('age_distribution.png')
plt.close()

# BMI distribution
if 'bmi' in df.columns:
    plt.figure(figsize=(8,4))
    sns.histplot(df['bmi'].dropna(), bins=30, kde=True)
    plt.title('BMI Distribution')
    plt.xlabel('BMI')
    plt.ylabel('Frequency')
    plt.savefig('bmi_distribution.png')
    plt.close()

# Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.close()

# Categorical feature: Smoking status
if 'smoking_status' in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x='smoking_status', data=df)
    plt.title('Smoking Status Distribution')
    plt.xlabel('Smoking Status')
    plt.ylabel('Count')
    plt.savefig('smoking_status_distribution.png')
    plt.close()

print('Charts saved: target_distribution.png, age_distribution.png, bmi_distribution.png, correlation_heatmap.png, smoking_status_distribution.png')
