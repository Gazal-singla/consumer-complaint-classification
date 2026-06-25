"""
preprocessing.py
----------------
Text preprocessing utilities for the Consumer Complaint Classification project.
"""

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Clean a single complaint narrative string.

    Steps:
      1. Lowercase
      2. Remove punctuation and special characters
      3. Remove stopwords
      4. Collapse multiple spaces

    Parameters
    ----------
    text : str
        Raw complaint narrative.

    Returns
    -------
    str
        Cleaned text.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[!@#$:).;,?&\-_/\\]", " ", text)

    # Remove digits
    text = re.sub(r"\d+", " ", text)

    # Remove stopwords
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS]

    # Rejoin and collapse spaces
    text = " ".join(tokens)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataframe(df: pd.DataFrame, text_col: str = "tweet") -> pd.DataFrame:
    """
    Apply text cleaning to an entire DataFrame column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing the text column.
    text_col : str
        Name of the column with complaint narratives.

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned text column.
    """
    df = df.copy()
    df[text_col] = df[text_col].astype(str).apply(clean_text)
    return df


def balance_classes(
    df: pd.DataFrame,
    label_col: str = "product",
    target_size: int = 7000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Oversample minority classes to a fixed target size using random sampling
    with replacement.

    Parameters
    ----------
    df : pd.DataFrame
        Training dataframe.
    label_col : str
        Name of the label column.
    target_size : int
        Number of samples per class after balancing.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Balanced dataframe.
    """
    import numpy as np

    rng = np.random.default_rng(random_state)
    balanced_parts = []

    for label, group in df.groupby(label_col):
        if len(group) >= target_size:
            # Downsample
            sampled = group.sample(n=target_size, random_state=random_state)
        else:
            # Oversample with replacement
            extra_idx = rng.choice(group.index, size=target_size - len(group), replace=True)
            extra = df.loc[extra_idx]
            sampled = pd.concat([group, extra])

        balanced_parts.append(sampled)

    balanced_df = pd.concat(balanced_parts).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return balanced_df


if __name__ == "__main__":
    # Quick smoke test
    sample = pd.DataFrame(
        {
            "tweet": [
                "I was CHARGED twice for the same transaction!!!",
                "The bank refused to close my account after multiple requests.",
                None,
            ],
            "product": ["credit_card", "retail_banking", "debt_collection"],
        }
    )
    result = preprocess_dataframe(sample)
    print(result["tweet"].tolist())
