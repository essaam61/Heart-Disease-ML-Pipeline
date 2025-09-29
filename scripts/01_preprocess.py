# 01_data_preprocessing.ipynb

# =============================
# 1. Import Required Libraries
# =============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

# =============================
# 2. Load Dataset
# =============================
df = pd.read_csv("D:/Courses/Sprints x Microsoft/AI & Machine Learning/heart_disease_project/data/heart_disease.csv")

print("Dataset Shape:", df.shape)
df.head()

# =============================
# 3. Check Missing Values
# =============================
print("\nMissing values per column:")
print(df.isna().sum())

# Drop rows with too many missing values or handle with imputation
df = df.dropna()   # (simple approach, can replace with imputation if needed)
print("\nAfter cleaning, dataset shape:", df.shape)

# =============================
# 4. Basic Info & Statistics
# =============================
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# =============================
# 5. Exploratory Data Analysis (EDA)
# =============================

# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Features")
plt.show()

# Distribution of target variable
sns.countplot(x="target", data=df, palette="Set2")
plt.title("Target Variable Distribution")
plt.show()

# Histograms of features
df.hist(figsize=(15, 12), bins=20, edgecolor="black")
plt.suptitle("Feature Distributions", fontsize=16)
plt.show()

# Boxplots for outlier detection
plt.figure(figsize=(15, 10))
sns.boxplot(data=df, orient="h")
plt.title("Boxplots of Features")
plt.show()

# =============================
# 6. Encoding Categorical Variables
# =============================
categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
print("After Encoding Shape:", df_encoded.shape)

# =============================
# 7. Feature Scaling
# =============================
scaler = StandardScaler()
numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]

df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])

print("\nAfter Scaling:")
print(df_encoded.head())

# =============================
# 8. Split into Train/Test Sets
# =============================
X = df_encoded.drop("target", axis=1)
y = df_encoded["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# =============================
# 9. Save Preprocessed Data
# =============================
X_train.to_csv("../data/X_train.csv", index=False)
X_test.to_csv("../data/X_test.csv", index=False)
y_train.to_csv("../data/y_train.csv", index=False)
y_test.to_csv("../data/y_test.csv", index=False)

print("\n✅ Preprocessing Complete. Cleaned and processed data saved!")
