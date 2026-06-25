"""
predict.py
----------
Load the saved model and classify new complaint text from the command line.

Usage:
    python predict.py --text "My bank charged me twice for the same transaction."
    python predict.py --file new_complaints.csv --text-col narrative
"""

import argparse
import pickle
import os

from preprocessing import clean_text

MODEL_DIR = "models/"


def load_artifacts(model_dir: str):
    with open(os.path.join(model_dir, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(model_dir, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    return model, vectorizer, le


def predict_text(text: str, model, vectorizer, le) -> str:
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred_enc = model.predict(vec)[0]
    return le.inverse_transform([pred_enc])[0]


def predict_file(path: str, text_col: str, model, vectorizer, le):
    import pandas as pd

    df = pd.read_csv(path)
    df["predicted_category"] = df[text_col].apply(
        lambda t: predict_text(str(t), model, vectorizer, le)
    )
    out_path = path.replace(".csv", "_predictions.csv")
    df.to_csv(out_path, index=False)
    print(f"Predictions saved to {out_path}")
    print(df[["predicted_category"]].value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict complaint category")
    parser.add_argument("--text", type=str, default=None, help="Single complaint text to classify")
    parser.add_argument("--file", type=str, default=None, help="CSV file with complaints")
    parser.add_argument("--text-col", type=str, default="narrative", help="Column name for text")
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR)
    args = parser.parse_args()

    model, vectorizer, le = load_artifacts(args.model_dir)

    if args.text:
        category = predict_text(args.text, model, vectorizer, le)
        print(f"\nComplaint : {args.text}")
        print(f"Predicted : {category}")
    elif args.file:
        predict_file(args.file, args.text_col, model, vectorizer, le)
    else:
        print("Provide --text or --file. See --help for usage.")
