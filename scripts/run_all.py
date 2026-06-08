"""
Full runner: read CSV, transform, preprocess, train, log to MLflow, save model.
Usage: python scripts/run_all.py [csv_path]
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / 'etl'))
sys.path.insert(0, str(repo_root / 'ml'))

load_dotenv(dotenv_path=repo_root / '.env')

CSV_DEFAULT = r"C:\Users\ASHWINI\OneDrive\Desktop\online_shoppers_intention__1_.csv"
csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_DEFAULT

print(f"Using CSV: {csv_path}")

import pandas as pd

# import transform and preprocess utilities
from transform import transform_data
from preprocess import preprocess

# ML imports
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle

# mlflow tracker
from mlflow_tracker import log_run, init_mlflow

# ensure ml dir exists
os.makedirs(repo_root / 'ml', exist_ok=True)

# load CSV
df = pd.read_csv(csv_path)
print(f"Raw rows: {len(df)}")

# apply transform if raw Month/VisitorType present, otherwise assume CSV already has one-hot columns
if 'Month' in df.columns or 'VisitorType' in df.columns:
    df_transformed = transform_data(df)
    print("Applied etl.transform.transform_data()")
else:
    print("CSV already contains one-hot Month/VisitorType columns — skipping transform")
    df_transformed = df.drop_duplicates().dropna()
    print(f"Transformed shape (after basic cleaning): {df_transformed.shape}")

# preprocess (saves scaler/selector/selected_features to ./ml)
X_resampled, y_resampled = preprocess(df_transformed)
print(f"After preprocess shapes: X={X_resampled.shape}, y={y_resampled.shape}")

# split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# train RandomForest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
print(f"Random Forest Accuracy: {rf_acc:.4f}")

# train XGBoost
xgb_model = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', use_label_encoder=False)
xgb_model.fit(X_train, y_train)
xgb_acc = accuracy_score(y_test, xgb_model.predict(X_test))
print(f"XGBoost Accuracy: {xgb_acc:.4f}")

# select best
if xgb_acc >= rf_acc:
    best_model = xgb_model
    best_name = 'XGBoost'
else:
    best_model = rf_model
    best_name = 'RandomForest'

print(f"Best Model: {best_name}")

# evaluate
y_pred = best_model.predict(X_test)
try:
    y_prob = best_model.predict_proba(X_test)[:, 1]
except Exception:
    y_prob = None

acc = accuracy_score(y_test, y_pred)
pre = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
if y_test.nunique() < 2 or y_prob is None:
    auc = None
else:
    auc = roc_auc_score(y_test, y_prob)

# log to mlflow
init_mlflow()
log_run(best_model, best_name, acc, pre, rec, f1, auc)

# save model to MODEL_PATH env var
model_path = os.getenv('MODEL_PATH', './ml/model.pkl')
model_path = Path(model_path)
if not model_path.is_absolute():
    model_path = (repo_root / model_path).resolve()

with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)

print(f"Saved best model to {model_path}")

print('Runner finished successfully')
