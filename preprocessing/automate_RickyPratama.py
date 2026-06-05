"""
automate_RickyPratama.py

Script otomatisasi preprocessing untuk dataset analisis sentimen Instagram.
Dataset mentah berasal dari hasil scraping review Instagram di Google Play Store.

Output utama:
- instagram_sentiment_preprocessed.csv
- train_preprocessed.csv
- test_preprocessed.csv
- label_mapping.json
- preprocessing_metadata.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


LABEL_MAPPING: Dict[str, int] = {
    "negatif": 0,
    "netral": 1,
    "positif": 2,
}


def clean_text(text: object) -> str:
    """Membersihkan teks review agar siap digunakan sebagai input model NLP klasik."""
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@[\w_]+", " ", text)
    text = re.sub(r"#", " ", text)
    text = re.sub(r"[^a-zA-ZÀ-ÿ0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def map_sentiment(score: object) -> str | None:
    """
    Membuat label sentimen dari rating Google Play Store.

    Aturan:
    - score 1   -> negatif
    - score 2-4 -> netral
    - score 5   -> positif
    """
    try:
        score = int(score)
    except (TypeError, ValueError):
        return None

    if score == 1:
        return "negatif"
    if score == 5:
        return "positif"
    return "netral"


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Mengubah raw dataframe menjadi dataframe yang siap dilatih."""
    required_columns = {"content", "score"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing_columns)}")

    data = df.copy()
    data["sentiment"] = data["score"].apply(map_sentiment)
    data["clean_content"] = data["content"].apply(clean_text)

    data = data.dropna(subset=["sentiment"])
    data = data[data["clean_content"].str.len() > 0].copy()
    data = data.drop_duplicates(subset=["clean_content"]).reset_index(drop=True)

    data["text_length"] = data["clean_content"].str.len()
    data["word_count"] = data["clean_content"].str.split().str.len()
    data["label"] = data["sentiment"].map(LABEL_MAPPING)

    output_columns = [
        "clean_content",
        "sentiment",
        "label",
        "score",
        "text_length",
        "word_count",
        "at",
        "thumbsUpCount",
        "reviewCreatedVersion",
        "appVersion",
    ]
    available_columns = [col for col in output_columns if col in data.columns]
    return data[available_columns].copy()


def run_preprocessing(
    input_path: str | Path,
    output_dir: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Menjalankan preprocessing end-to-end dan menyimpan hasilnya ke folder output."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(input_path)
    preprocessed_df = preprocess_dataframe(raw_df)

    train_df, test_df = train_test_split(
        preprocessed_df,
        test_size=test_size,
        random_state=random_state,
        stratify=preprocessed_df["label"],
    )

    preprocessed_df.to_csv(output_dir / "instagram_sentiment_preprocessed.csv", index=False)
    train_df.to_csv(output_dir / "train_preprocessed.csv", index=False)
    test_df.to_csv(output_dir / "test_preprocessed.csv", index=False)

    with open(output_dir / "label_mapping.json", "w", encoding="utf-8") as file:
        json.dump(LABEL_MAPPING, file, indent=2, ensure_ascii=False)

    metadata = {
        "project": "Instagram Google Play Store Sentiment Analysis",
        "raw_shape": list(raw_df.shape),
        "preprocessed_shape": list(preprocessed_df.shape),
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "text_column": "content",
        "target_source_column": "score",
        "created_target_column": "sentiment",
        "label_mapping": LABEL_MAPPING,
        "score_to_sentiment_rule": {"1": "negatif", "2-4": "netral", "5": "positif"},
        "test_size": test_size,
        "random_state": random_state,
        "cleaning_steps": [
            "lowercase text",
            "remove URLs",
            "remove mentions",
            "remove hashtag symbols",
            "remove non-alphanumeric characters except whitespace",
            "normalize whitespace",
            "drop empty cleaned text",
            "drop duplicate cleaned text",
            "create text_length and word_count features",
            "stratified train-test split",
        ],
    }
    with open(output_dir / "preprocessing_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    return preprocessed_df, train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocessing dataset sentimen Instagram.")
    parser.add_argument(
        "--input",
        default="../instagram_sentiment_raw/dataset.csv",
        help="Path dataset raw CSV.",
    )
    parser.add_argument(
        "--output",
        default="instagram_sentiment_preprocessing",
        help="Folder output hasil preprocessing.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporsi test set.")
    parser.add_argument("--random-state", type=int, default=42, help="Random state split.")
    args = parser.parse_args()

    preprocessed_df, train_df, test_df = run_preprocessing(
        input_path=args.input,
        output_dir=args.output,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print("Preprocessing selesai.")
    print(f"Total data preprocessing: {preprocessed_df.shape}")
    print(f"Train set: {train_df.shape}")
    print(f"Test set: {test_df.shape}")
    print("Distribusi label:")
    print(preprocessed_df["sentiment"].value_counts())


if __name__ == "__main__":
    main()
