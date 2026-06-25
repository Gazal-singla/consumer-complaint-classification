"""
train.py
--------
Train TF-IDF + classical ML models for consumer complaint classification.
Saves the best model and vectorizer to the models/ directory.

Usage:
    python train.py --data complaints_processed.csv --output models/
"""

import argparse
import os
import pickle
import warnings

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

from preprocessing import preprocess_dataframe, balance_classes

warnings.filterwarnings("ignore")


MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "linear_svm": LinearSVC(max_iter=2000, C=1.0, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Standardise column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    rename_map = {}
    for col in df.columns:
        if "narrative" in col:
            rename_map[col] = "tweet"
        if col == "product":
            rename_map[col] = "product"

    df = df.rename(columns=rename_map)

    if "unnamed:_0" in df.columns:
        df = df.drop(columns=["unnamed:_0"])

    df = df.dropna(subset=["tweet", "product"])
    return df


def train(data_path: str, output_dir: str, balance: bool = True):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading data from {data_path} ...")
    df = load_data(data_path)
    print(f"  Loaded {len(df):,} rows | {df['product'].nunique()} classes")

    print("Preprocessing text ...")
    df = preprocess_dataframe(df, text_col="tweet")

    if balance:
        print("Balancing classes ...")
        df = balance_classes(df, label_col="product", target_size=7000)
        print(f"  Balanced dataset size: {len(df):,}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["tweet"], df["product"], test_size=0.20, random_state=42, stratify=df["product"]
    )

    print("Fitting TF-IDF vectorizer ...")
    vectorizer = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    results = {}
    best_acc = 0.0
    best_model_name = None

    for name, clf in MODELS.items():
        print(f"\nTraining {name} ...")
        clf.fit(X_train_tfidf, y_train_enc)
        preds = clf.predict(X_test_tfidf)
        acc = accuracy_score(y_test_enc, preds)
        results[name] = acc
        print(f"  Accuracy: {acc:.4f}")
        print(classification_report(y_test_enc, preds, target_names=le.classes_))

        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_clf = clf

    print(f"\nBest model: {best_model_name}  (accuracy={best_acc:.4f})")

    # Persist best model and vectorizer
    model_path = os.path.join(output_dir, "best_model.pkl")
    vec_path = os.path.join(output_dir, "tfidf_vectorizer.pkl")
    le_path = os.path.join(output_dir, "label_encoder.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(best_clf, f)
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(le_path, "wb") as f:
        pickle.dump(le, f)

    print(f"Saved model  -> {model_path}")
    print(f"Saved vectorizer -> {vec_path}")
    print(f"Saved label encoder -> {le_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train complaint classifier")
    parser.add_argument("--data", default="complaints_processed.csv", help="Path to CSV dataset")
    parser.add_argument("--output", default="models/", help="Directory to save artifacts")
    parser.add_argument(
        "--no-balance", dest="balance", action="store_false", help="Skip class balancing"
    )
    parser.set_defaults(balance=True)
    args = parser.parse_args()

    train(args.data, args.output, args.balance)
