# =========================================================
# File Name: task16_hyperparameter_tuning.py
# Task 16: Hyperparameter Tuning using GridSearchCV
# Dataset: titanic.csv
# Output: best_tuned_model.pkl
# =========================================================

# 1. Import Libraries
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------------------------------------------------------
# 2. Load Dataset
# ---------------------------------------------------------
df = pd.read_csv("titanic.csv")

# ---------------------------------------------------------
# 3. Separate Features and Target
# ---------------------------------------------------------
X = df.drop("Survived", axis=1)
y = df["Survived"]

# ---------------------------------------------------------
# 4. Identify Numerical and Categorical Columns
# ---------------------------------------------------------
num_features = X.select_dtypes(include=["int64", "float64"]).columns
cat_features = X.select_dtypes(include=["object"]).columns

# ---------------------------------------------------------
# 5. Create Preprocessing Pipeline
# ---------------------------------------------------------
num_transformer = Pipeline([
    ("scaler", StandardScaler())
])

cat_transformer = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features)
])

# ---------------------------------------------------------
# 6. Create Model Pipeline
# ---------------------------------------------------------
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

# ---------------------------------------------------------
# 7. Train-Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------
# 8. Default Model Training
# ---------------------------------------------------------
pipeline.fit(X_train, y_train)
y_pred_default = pipeline.predict(X_test)

default_accuracy = accuracy_score(y_test, y_pred_default)

# ---------------------------------------------------------
# 9. Define Hyperparameter Grid
# ---------------------------------------------------------
param_grid = {
    "classifier__n_estimators": [50, 100, 200],
    "classifier__max_depth": [None, 5, 10],
    "classifier__min_samples_split": [2, 5]
}

# ---------------------------------------------------------
# 10. Apply GridSearchCV
# ---------------------------------------------------------
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# ---------------------------------------------------------
# 11. Extract Best Model and Evaluate
# ---------------------------------------------------------
best_model = grid_search.best_estimator_
best_params = grid_search.best_params_

y_pred_best = best_model.predict(X_test)

best_accuracy = accuracy_score(y_test, y_pred_best)
best_precision = precision_score(y_test, y_pred_best)
best_recall = recall_score(y_test, y_pred_best)
best_f1 = f1_score(y_test, y_pred_best)

# ---------------------------------------------------------
# 12. Print Results
# ---------------------------------------------------------
print("===== Best Parameters =====")
print(best_params)

print("\n===== Performance Comparison =====")
print("Default Accuracy :", default_accuracy)
print("Tuned Accuracy   :", best_accuracy)
print("Tuned Precision  :", best_precision)
print("Tuned Recall     :", best_recall)
print("Tuned F1 Score   :", best_f1)

# ---------------------------------------------------------
# 13. Save Best Tuned Model
# ---------------------------------------------------------
joblib.dump(best_model, "best_tuned_model.pkl")
print("\nBest tuned model saved as 'best_tuned_model.pkl'")
