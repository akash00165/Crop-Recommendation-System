"""
train_model.py
───────────────────────────────────────────────────────
Trains a Random Forest crop recommendation model.
Steps:
  1. Load dataset (CSV)
  2. Exploratory Data Analysis (EDA)
  3. Preprocessing  — label encoding + standard scaling
  4. Train/test split
  5. Train & compare: Decision Tree, Naive Bayes, SVM, Random Forest
  6. Evaluate best model — accuracy, classification report, confusion matrix
  7. Save model + scaler + label encoder via joblib

Usage:
  python train_model.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

DATA_PATH   = "../data/crop_data.csv"
OUTPUT_DIR  = "../model"
PLOTS_DIR   = "../plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── 1. Load ──────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print("=" * 60)
print(f"Dataset shape : {df.shape}")
print(f"Crops         : {sorted(df['label'].unique())}")
print("\nFirst 5 rows:")
print(df.head())
print("\nDescriptive stats:")
print(df.describe().round(2))

# ── 2. EDA plots ─────────────────────────────────────────────────────────────
features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, feat in enumerate(features):
    axes[i].hist(df[feat], bins=30, color="#1D9E75", edgecolor="white")
    axes[i].set_title(feat)
    axes[i].set_xlabel("")
axes[-1].set_visible(False)
plt.suptitle("Feature distributions", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/feature_distributions.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nSaved: feature_distributions.png")

plt.figure(figsize=(9, 7))
corr = df[features].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Greens", linewidths=0.5)
plt.title("Feature correlation heatmap")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/correlation_heatmap.png", dpi=120)
plt.close()
print("Saved: correlation_heatmap.png")

# ── 3. Preprocessing ─────────────────────────────────────────────────────────
le = LabelEncoder()
df["crop_encoded"] = le.fit_transform(df["label"])

X = df[features].values
y = df["crop_encoded"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 4. Train / test split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

# ── 5. Compare models ────────────────────────────────────────────────────────
models = {
    "Decision Tree":  DecisionTreeClassifier(random_state=42),
    "Naive Bayes":    GaussianNB(),
    "SVM":            SVC(kernel="rbf", C=10, gamma="scale", random_state=42),
    "Random Forest":  RandomForestClassifier(
                          n_estimators=100, max_depth=None,
                          random_state=42, n_jobs=-1),
}

print("\n" + "=" * 60)
print(f"{'Model':<20} {'Train Acc':>10} {'Test Acc':>10} {'CV Mean':>10} {'CV Std':>8}")
print("-" * 60)

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring="accuracy")
    results[name] = dict(
        model=model, train=train_acc, test=test_acc,
        cv_mean=cv_scores.mean(), cv_std=cv_scores.std()
    )
    print(f"{name:<20} {train_acc:>10.4f} {test_acc:>10.4f} "
          f"{cv_scores.mean():>10.4f} {cv_scores.std():>8.4f}")

# ── 6. Evaluate best (Random Forest) ─────────────────────────────────────────
best_name  = "Random Forest"
best_model = results[best_name]["model"]
y_pred     = best_model.predict(X_test)
crop_names = le.classes_

print(f"\n{'=' * 60}")
print(f"Best model: {best_name}")
print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=crop_names))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=crop_names, yticklabels=crop_names)
plt.title("Confusion matrix — Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/confusion_matrix.png", dpi=120)
plt.close()
print("Saved: confusion_matrix.png")

importances = best_model.feature_importances_
fi_df = pd.DataFrame({"feature": features, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=True)
plt.figure(figsize=(8, 5))
plt.barh(fi_df["feature"], fi_df["importance"], color="#1D9E75")
plt.title("Feature importances — Random Forest")
plt.xlabel("Mean decrease in impurity")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/feature_importance.png", dpi=120)
plt.close()
print("Saved: feature_importance.png")

accuracy_vals = [r["test"] for r in results.values()]
plt.figure(figsize=(8, 4))
bars = plt.bar(list(results.keys()), accuracy_vals, color=["#B4B2A9","#B4B2A9","#B4B2A9","#1D9E75"])
plt.ylim(0.5, 1.05)
plt.ylabel("Test accuracy")
plt.title("Model comparison")
for bar, val in zip(bars, accuracy_vals):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{val:.3f}", ha="center", va="bottom", fontsize=11)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/model_comparison.png", dpi=120)
plt.close()
print("Saved: model_comparison.png")

# ── 7. Save artifacts ─────────────────────────────────────────────────────────
joblib.dump(best_model, f"{OUTPUT_DIR}/crop_model.pkl")
joblib.dump(scaler,     f"{OUTPUT_DIR}/scaler.pkl")
joblib.dump(le,         f"{OUTPUT_DIR}/label_encoder.pkl")
print(f"\nModel artifacts saved to {OUTPUT_DIR}/")
print("  crop_model.pkl")
print("  scaler.pkl")
print("  label_encoder.pkl")
print("\nDone!")
