# forest_cover_rf_xgb.py

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

# ------------------------------
# 1. Load Dataset
# ------------------------------
print("Loading Covertype dataset...")
data = fetch_covtype()
X = data.data
y = data.target

print(f"Dataset shape: {X.shape}, Labels: {np.unique(y)}")

# ------------------------------
# 2. Train/Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 3. Random Forest Classifier
# ------------------------------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
print("\nRandom Forest Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# ------------------------------
# 4. XGBoost Classifier (Fixed)
# ------------------------------
print("\nTraining XGBoost...")

# Shift labels 1–7 → 0–6 for XGBoost
y_train_xgb = y_train - 1
y_test_xgb = y_test - 1

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=10,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric="mlogloss"
)
xgb.fit(X_train, y_train_xgb)

# Predict (shift back to 1–7 for evaluation)
y_pred_xgb = xgb.predict(X_test) + 1

print("\nXGBoost Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))

# ------------------------------
# 5. Feature Importance
# ------------------------------
def plot_feature_importance(model, model_name):
    importances = model.feature_importances_
    indices = np.argsort(importances)[-15:]  # top 15 features
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), importances[indices], align="center")
    plt.yticks(range(len(indices)), [f"f{i}" for i in indices])
    plt.xlabel("Importance")
    plt.title(f"Top 15 Features - {model_name}")
    plt.tight_layout()
    plt.show()

print("\nPlotting feature importance...")
plot_feature_importance(rf, "Random Forest")
plot_feature_importance(xgb, "XGBoost")

# ------------------------------
# 6. Bonus: Hyperparameter Tuning (GridSearchCV)
# ------------------------------
print("\nRunning hyperparameter tuning on Random Forest (small grid)...")
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, 15],
}
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    cv=3,
    scoring="accuracy",
    verbose=1
)
grid_search.fit(X_train, y_train)

print("\nBest Parameters (Random Forest):", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)
