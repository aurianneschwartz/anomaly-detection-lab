import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix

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


def plot_confusion_matrices(model_lr, X_test_lr, model_rf, X_test_rf, y_test, dataset_name, save_path):
    """
    This function generates the confusion matrices for the two models used.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # for Logistic Regression
    y_pred_lr = model_lr.predict(X_test_lr)
    cm_lr = confusion_matrix(y_test, y_pred_lr)
    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title(f"Logistic Regression - {dataset_name}")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # for Random Forest
    y_pred_rf = model_rf.predict(X_test_rf)
    cm_rf = confusion_matrix(y_test, y_pred_rf)
    sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1])
    axes[1].set_title(f"Random Forest - {dataset_name}")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.suptitle(f"Confusion Matrices : {dataset_name}", fontsize=16)
    plt.tight_layout()
    
    plt.savefig(save_path)
    plt.close()


# -------------------
# HDFS_v1 
#--------------------
print("---  HDFS_v1 ---")

hdfs_path = "result/HDFS_v1/HDFS_matrix.csv"
df_hdfs = pd.read_csv(hdfs_path)
y_hdfs = df_hdfs["Label"]
X_hdfs = df_hdfs.drop(columns=["Label", "BlockId"], errors="ignore")

# split of the dataset with the method 80/20
X_train_hdfs, X_test_hdfs, y_train_hdfs, y_test_hdfs = train_test_split(
    X_hdfs, y_hdfs, test_size=0.2, random_state=42, stratify=y_hdfs  
)

# correlation cleaning
X_train_hdfs_corr, dropped_hdfs = drop_correlated_features(
    X_train_hdfs, 
    threshold=0.75, 
    heatmap_path="result/HDFS_v1/HDFS_correlation_matrix.png"  
)
X_test_hdfs_corr = X_test_hdfs.drop(columns=dropped_hdfs, errors="ignore")

scaler_hdfs = StandardScaler()
X_train_hdfs_scaled = scaler_hdfs.fit_transform(X_train_hdfs_corr)
X_test_hdfs_scaled = scaler_hdfs.transform(X_test_hdfs_corr)


logreg_hdfs = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
logreg_hdfs.fit(X_train_hdfs_scaled, y_train_hdfs)
evaluate_model("HDFS - Logistic Regression", logreg_hdfs, X_test_hdfs_scaled, y_test_hdfs)

rf_hdfs = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced")
rf_hdfs.fit(X_train_hdfs_corr, y_train_hdfs)
evaluate_model("HDFS - Random Forest", rf_hdfs, X_test_hdfs_corr, y_test_hdfs)

plot_confusion_matrices(
    logreg_hdfs, X_test_hdfs_scaled,
    rf_hdfs, X_test_hdfs_corr,
    y_test_hdfs, "HDFS", "result/HDFS_v1/HDFS_confusion_matrices.png"
)


# --------------------
# Openstack
#--------------------
print("\n--- OPENSTACK ---")

os_path = "result/OpenStack/openstack_matrix.csv"
df_os = pd.read_csv(os_path)
y_os = df_os["Label"]
X_os = df_os.drop(columns=["Label", "Start_Time", "End_Time"], errors="ignore")

# split of the dataset with the method 80/20
X_train_os, X_test_os, y_train_os, y_test_os = train_test_split(
    X_os, y_os, test_size=0.2, random_state=42, stratify=y_os
)

# correlation cleaning
X_train_os_corr, dropped_os = drop_correlated_features(
    X_train_os, 
    threshold=0.75,
    heatmap_path="result/OpenStack/OpenStack_correlation_matrix.png" 
)
X_test_os_corr = X_test_os.drop(columns=dropped_os, errors="ignore")

scaler_os = StandardScaler()
X_train_os_scaled = scaler_os.fit_transform(X_train_os_corr)
X_test_os_scaled = scaler_os.transform(X_test_os_corr)

logreg_os = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
logreg_os.fit(X_train_os_scaled, y_train_os)
evaluate_model("OpenStack - Logistic Regression", logreg_os, X_test_os_scaled, y_test_os)

rf_os = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced")
rf_os.fit(X_train_os_corr, y_train_os)
evaluate_model("OpenStack - Random Forest", rf_os, X_test_os_corr, y_test_os)

plot_confusion_matrices(
    logreg_os, X_test_os_scaled,
    rf_os, X_test_os_corr,
    y_test_os, "OpenStack", "result/OpenStack/OpenStack_confusion.png"
)