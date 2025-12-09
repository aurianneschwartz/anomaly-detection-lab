import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.inspection import permutation_importance

def drop_correlated_features(X, threshold, heatmap_path=None):
    """
    This function removes the columns whose pairwise correlation is higher than the threshold provided as input.
    It is possible to save the heatmap of the correlation matrix by providing the optional argument heatmap_path.
    """
    # step 1 : calculation of the matrix
    corr_matrix_full = X.corr()

    # step 2 : save the heatmap if required
    if heatmap_path:
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            corr_matrix_full,
            cmap='coolwarm',
            center=0,
            linewidths=0.5,
            square=True
        )
        plt.title("Correlation Matrix")
        plt.tight_layout()
        plt.savefig(heatmap_path, dpi=300)
        plt.close()

    # step 3 : removal of highly correlated columns
    corr_matrix_abs = corr_matrix_full.abs()
    upper = corr_matrix_abs.where(
        np.triu(np.ones(corr_matrix_abs.shape), k=1).astype(bool)
    )

    to_drop = [
        column for column in upper.columns
        if any(upper[column] > threshold)
    ]

    X_reduced = X.drop(columns=to_drop, errors="ignore")
    return X_reduced, to_drop

def evaluate_model(name, model, X_test, y_test):
    """
    This function computes the following metrics: AUC, precision and recall.
    """
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba") and len(np.unique(y_test)) > 1:
        y_scores = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_scores)
    else:
        auc = np.nan

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)

    print(f"\n=== {name}'s performance===")
    print(f"AUC        : {auc:.4f}" if not np.isnan(auc) else "AUC : NA")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")


# -------------------
# HDFS_v1
#--------------------

print("--- HDFS_v1 ---")
hdfs_path = "result/HDFS_v1/HDFS_matrix.csv"
df_hdfs = pd.read_csv(hdfs_path)

y_hdfs = df_hdfs["Label"]
X_hdfs = df_hdfs.drop(columns=["Label", "BlockId"], errors="ignore")

# split 80/20
X_train_hdfs, X_test_hdfs, y_train_hdfs, y_test_hdfs = train_test_split(
    X_hdfs, y_hdfs, test_size=0.2, random_state=42, stratify=y_hdfs
)

X_train_hdfs_corr, dropped_hdfs = drop_correlated_features(
    X_train_hdfs,
    threshold=0.75,
)
X_test_hdfs_corr = X_test_hdfs.drop(columns=dropped_hdfs, errors="ignore")

scaler_hdfs = StandardScaler()
X_train_hdfs_scaled = scaler_hdfs.fit_transform(X_train_hdfs_corr)
X_test_hdfs_scaled = scaler_hdfs.transform(X_test_hdfs_corr)

# Logistic Regression without balancing
logreg_hdfs_unbalanced = LogisticRegression(max_iter=1000, class_weight=None, n_jobs=-1)
logreg_hdfs_unbalanced.fit(X_train_hdfs_scaled, y_train_hdfs)

evaluate_model(
    "HDFS - Logistic Regression (unbalanced)",
    logreg_hdfs_unbalanced,
    X_test_hdfs_scaled,
    y_test_hdfs,
)

# Random Forest without balancing
rf_hdfs_unbalanced = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    n_jobs=-1,
    class_weight=None,
)
rf_hdfs_unbalanced.fit(X_train_hdfs_corr, y_train_hdfs)

evaluate_model(
    "HDFS - Random Forest (unbalanced)",
    rf_hdfs_unbalanced,
    X_test_hdfs_corr,
    y_test_hdfs,
)

feature_names_hdfs = np.array(X_train_hdfs_corr.columns)

# Permutation importance for Random Forest
result_hdfs = permutation_importance(
    rf_hdfs_unbalanced,
    X_test_hdfs_corr,
    y_test_hdfs,
    n_repeats=20,
    random_state=42,
    n_jobs=-1,
    scoring="recall",
)

importances_hdfs = result_hdfs.importances_mean
indices_hdfs = np.argsort(importances_hdfs)[::-1]

top_k_hdfs = min(10, len(feature_names_hdfs))
top_idx_hdfs = indices_hdfs[:top_k_hdfs]

plt.figure(figsize=(8, 4))
plt.bar(
    range(top_k_hdfs),
    importances_hdfs[top_idx_hdfs],
    color="lightcoral",
)

plt.xticks(
    range(top_k_hdfs),
    feature_names_hdfs[top_idx_hdfs],
    rotation=45,
    ha="right",
)
plt.ylabel("Mean decrease in recall")
plt.title("HDFS - Top features (permutation importance, Random Forest)")
plt.tight_layout()
plt.savefig(
    "result/HDFS_v1/HDFS_permutation_importance_RF.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("\nTop HDFS features (permutation importance - Random Forest):")
for rank, idx in enumerate(top_idx_hdfs, start=1):
    print(f"{rank}. {feature_names_hdfs[idx]} : {importances_hdfs[idx]:.4f}")

# Permutation importance for Logistic Regression
result_hdfs_lr = permutation_importance(
    logreg_hdfs_unbalanced,
    X_test_hdfs_scaled,
    y_test_hdfs,
    n_repeats=20,
    random_state=42,
    n_jobs=-1,
    scoring="recall",
)

importances_hdfs_lr = result_hdfs_lr.importances_mean
indices_hdfs_lr = np.argsort(importances_hdfs_lr)[::-1]

top_k_hdfs_lr = min(10, len(feature_names_hdfs))
top_idx_hdfs_lr = indices_hdfs_lr[:top_k_hdfs_lr]

plt.figure(figsize=(8, 4))
plt.bar(
    range(top_k_hdfs_lr),
    importances_hdfs_lr[top_idx_hdfs_lr],
    color="lightcoral",
)

plt.xticks(
    range(top_k_hdfs_lr),
    feature_names_hdfs[top_idx_hdfs_lr],
    rotation=45,
    ha="right",
)
plt.ylabel("Mean decrease in recall")
plt.title("HDFS - Top features (permutation importance, Logistic Regression)")
plt.tight_layout()
plt.savefig(
    "result/HDFS_v1/HDFS_permutation_importance_LR.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("\nTop HDFS features (permutation importance - Logistic Regression):")
for rank, idx in enumerate(top_idx_hdfs_lr, start=1):
    print(f"{rank}. {feature_names_hdfs[idx]} : {importances_hdfs_lr[idx]:.4f}")


# -------------------
# OPENSTACK
#--------------------

print("\n--- OPENSTACK ---")

os_path = "result/OpenStack/openstack_matrix.csv"
df_os = pd.read_csv(os_path)

y_os = df_os["Label"]
X_os = df_os.drop(columns=["Label", "Start_Time", "End_Time"], errors="ignore")

X_train_os, X_test_os, y_train_os, y_test_os = train_test_split(
    X_os, y_os, test_size=0.2, random_state=42, stratify=y_os
)

X_train_os_corr, dropped_os = drop_correlated_features(
    X_train_os,
    threshold=0.75,
    heatmap_path="result/OpenStack/OpenStack_correlation_matrix_unbalanced.png",
)
X_test_os_corr = X_test_os.drop(columns=dropped_os, errors="ignore")

scaler_os = StandardScaler()
X_train_os_scaled = scaler_os.fit_transform(X_train_os_corr)
X_test_os_scaled = scaler_os.transform(X_test_os_corr)

# Logistic Regression without balancing
logreg_os_unbalanced = LogisticRegression(max_iter=1000, class_weight=None, n_jobs=-1)
logreg_os_unbalanced.fit(X_train_os_scaled, y_train_os)

evaluate_model(
    "OpenStack - Logistic Regression (unbalanced)",
    logreg_os_unbalanced,
    X_test_os_scaled,
    y_test_os,
)

# Random Forest without balancing
rf_os_unbalanced = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    n_jobs=-1,
    class_weight=None,
)
rf_os_unbalanced.fit(X_train_os_corr, y_train_os)

evaluate_model(
    "OpenStack - Random Forest (unbalanced)",
    rf_os_unbalanced,
    X_test_os_corr,
    y_test_os,
)

feature_names_os = np.array(X_train_os_corr.columns)

# Permutation importance for Random Forest
result_os = permutation_importance(
    rf_os_unbalanced,
    X_test_os_corr,
    y_test_os,
    n_repeats=20,
    random_state=42,
    n_jobs=-1,
    scoring="recall",
)

importances_os = result_os.importances_mean
indices_os = np.argsort(importances_os)[::-1]

top_k_os = min(10, len(feature_names_os))
top_idx_os = indices_os[:top_k_os]

plt.figure(figsize=(8, 4))
plt.bar(
    range(top_k_os),
    importances_os[top_idx_os],
    color="lightcoral",
)

plt.xticks(
    range(top_k_os),
    feature_names_os[top_idx_os],
    rotation=45,
    ha="right",
)
plt.ylabel("Mean decrease in recall")
plt.title("OpenStack - Top features (permutation importance, Random Forest)")
plt.tight_layout()
plt.savefig(
    "result/OpenStack/OpenStack_permutation_importance_RF.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("\nTop OpenStack features (permutation importance - Random Forest):")
for rank, idx in enumerate(top_idx_os, start=1):
    print(f"{rank}. {feature_names_os[idx]} : {importances_os[idx]:.4f}")

# Permutation importance for Logistic Regression
result_os_lr = permutation_importance(
    logreg_os_unbalanced,
    X_test_os_scaled,
    y_test_os,
    n_repeats=20,
    random_state=42,
    n_jobs=-1,
    scoring="recall",
)

importances_os_lr = result_os_lr.importances_mean
indices_os_lr = np.argsort(importances_os_lr)[::-1]

top_k_os_lr = min(10, len(feature_names_os))
top_idx_os_lr = indices_os_lr[:top_k_os_lr]

plt.figure(figsize=(8, 4))
plt.bar(
    range(top_k_os_lr),
    importances_os_lr[top_idx_os_lr],
    color="lightcoral",
)

plt.xticks(
    range(top_k_os_lr),
    feature_names_os[top_idx_os_lr],
    rotation=45,
    ha="right",
)
plt.ylabel("Mean decrease in recall")
plt.title("OpenStack - Top features (permutation importance, Logistic Regression)")
plt.tight_layout()
plt.savefig(
    "result/OpenStack/OpenStack_permutation_importance_LR.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("\nTop OpenStack features (permutation importance - Logistic Regression):")
for rank, idx in enumerate(top_idx_os_lr, start=1):
    print(f"{rank}. {feature_names_os[idx]} : {importances_os_lr[idx]:.4f}")
