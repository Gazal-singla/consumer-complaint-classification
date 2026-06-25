"""
evaluate.py
-----------
Evaluate a saved model on a held-out test CSV and produce a full metrics report
including accuracy, precision, recall, F1, and a confusion matrix heatmap.

Usage:
    python evaluate.py --data complaints_processed.csv
"""

import argparse
import os
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split

from preprocessing import preprocess_dataframe

warnings.filterwarnings("ignore")

MODEL_DIR = "models/"
REPORTS_DIR = "reports/"


def load_artifacts(model_dir: str):
    with open(os.path.join(model_dir, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(model_dir, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    return model, vectorizer, le


def plot_confusion_matrix(cm: np.ndarray, labels: list, output_path: str):
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved -> {output_path}")


def evaluate(data_path: str, model_dir: str, reports_dir: str):
    os.makedirs(reports_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    rename_map = {}
    for col in df.columns:
        if "narrative" in col:
            rename_map[col] = "tweet"
    df = df.rename(columns=rename_map)
    if "unnamed:_0" in df.columns:
        df = df.drop(columns=["unnamed:_0"])
    df = df.dropna(subset=["tweet", "product"])

    df = preprocess_dataframe(df, text_col="tweet")

    _, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["product"])

    model, vectorizer, le = load_artifacts(model_dir)

    X_test = vectorizer.transform(test_df["tweet"])
    y_true = le.transform(test_df["product"])
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted")
    rec = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")

    print("=" * 55)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print("=" * 55)
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=le.classes_))

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, list(le.classes_), os.path.join(reports_dir, "confusion_matrix.png"))

    # Save summary CSV
    report_dict = classification_report(y_true, y_pred, target_names=le.classes_, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(reports_dir, "classification_report.csv"))
    print(f"Classification report saved -> {reports_dir}classification_report.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate complaint classifier")
    parser.add_argument("--data", default="complaints_processed.csv")
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--reports-dir", default=REPORTS_DIR)
    args = parser.parse_args()

    evaluate(args.data, args.model_dir, args.reports_dir)
