"""
Student Performance Prediction - Improved Script
Usage:
 - Place a CSV at data/student_performance.csv with columns:
   attendance, study_hours, previous_score, extra_classes (Yes/No), performance (Pass/Fail)
 - Or the script will fall back to a small sample dataset.
 - Runs preprocessing, grid search for RandomForest, evaluation, and saves model to models/.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# -----------------------
# Load dataset (CSV fallback to sample)
# -----------------------
DATA_PATH = Path("data/student_performance.csv")
if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
else:
    # fallback sample (same columns as your example)
    df = pd.DataFrame({
        'attendance': [85, 70, 90, 60, 75, 95, 55, 80, 65, 88],
        'study_hours': [3, 2, 4, 1, 2, 5, 1, 3, 2, 4],
        'previous_score': [78, 65, 88, 55, 60, 92, 50, 75, 58, 85],
        'extra_classes': ['Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes'],
        'performance': ['Pass', 'Fail', 'Pass', 'Fail', 'Fail', 'Pass', 'Fail', 'Pass', 'Fail', 'Pass']
    })

# Basic sanity checks
expected_cols = {'attendance', 'study_hours', 'previous_score', 'extra_classes', 'performance'}
if not expected_cols.issubset(df.columns):
    raise ValueError(f"Dataset must contain columns: {expected_cols}")

# -----------------------
# Preprocessing
# -----------------------
# Handle missing numeric values
num_cols = ['attendance', 'study_hours', 'previous_score']
for c in num_cols:
    if df[c].isnull().any():
        df[c] = df[c].fillna(df[c].median())

# Handle missing categorical
if df['extra_classes'].isnull().any():
    df['extra_classes'] = df['extra_classes'].fillna(df['extra_classes'].mode()[0])

# Encode categorical columns using explicit mapping
df['extra_classes'] = df['extra_classes'].map({'Yes': 1, 'No': 0})
if df['extra_classes'].isnull().any():
    # If other values exist, fallback using factorize
    df['extra_classes'], _ = pd.factorize(df['extra_classes'])

# Map target
df['performance'] = df['performance'].map({'Pass': 1, 'Fail': 0})
if df['performance'].isnull().any():
    # fallback to factorize if unexpected values
    df['performance'], _ = pd.factorize(df['performance'])

# Features and target
X = df[num_cols + ['extra_classes']]
y = df['performance'].astype(int)

# -----------------------
# Train/test split (stratified)
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------
# Pipeline and model selection
# -----------------------
# Use a pipeline so scaling can be applied for non-tree models if desired.
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(random_state=42))
])

param_grid = {
    "clf__n_estimators": [50, 100],
    "clf__max_depth": [None, 5, 10],
    "clf__min_samples_split": [2, 5]
}

cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=0)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# -----------------------
# Evaluation
# -----------------------
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# If probability available, compute ROC AUC
if hasattr(best_model, "predict_proba"):
    y_proba = best_model.predict_proba(X_test)[:, 1]
    try:
        auc = roc_auc_score(y_test, y_proba)
        print(f"ROC AUC: {auc:.4f}")
    except Exception:
        pass

# Cross-validated accuracy on whole training set
cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"Cross-validated accuracy (train): mean={cv_scores.mean():.4f} std={cv_scores.std():.4f}")

# -----------------------
# Feature importance (for tree-based models)
# -----------------------
clf = best_model.named_steps['clf']
if hasattr(clf, "feature_importances_"):
    fi = clf.feature_importances_
    features = X.columns
    fi_df = pd.DataFrame({"feature": features, "importance": fi}).sort_values("importance", ascending=False)
    print("\nFeature importances:")
    print(fi_df.to_string(index=False))

    plt.figure(figsize=(6, 4))
    sns.barplot(data=fi_df, x="importance", y="feature")
    plt.title("Feature Importances")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/feature_importances.png")
    plt.close()

# -----------------------
# Save model
# -----------------------
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/student_performance_model.joblib")
print("Saved trained model to models/student_performance_model.joblib")

# -----------------------
# Prediction helper
# -----------------------
def predict_student(attendance, study_hours, previous_score, extra_classes_yes_no):
    """
    Predicts probability and class for a single student.
    extra_classes_yes_no: 'Yes' or 'No' or 1/0
    Returns: dict with predicted_class, probability
    """
    if isinstance(extra_classes_yes_no, str):
        e = 1 if extra_classes_yes_no.lower() == 'yes' else 0
    else:
        e = int(bool(extra_classes_yes_no))
    x = np.array([[attendance, study_hours, previous_score, e]])
    proba = best_model.predict_proba(x)[0][1] if hasattr(best_model, "predict_proba") else None
    pred = int(best_model.predict(x)[0])
    return {"predicted_class": "Pass" if pred == 1 else "Fail", "probability_pass": float(proba) if proba is not None else None}

# Example prediction
example = predict_student(82, 3, 80, 'Yes')
print("Example prediction:", example)