import pandas as pd
from config import DATASET_PATH


def load_dataset(file_path=DATASET_PATH):

    # Load CSV or JSON dataset
    if str(file_path).lower().endswith(".csv"):
        df = pd.read_csv(file_path)

    elif str(file_path).lower().endswith(".json"):
        df = pd.read_json(file_path)

    else:
        raise ValueError("Only CSV and JSON files are supported.")

    # Clean column names
    df.columns = df.columns.str.strip().str.lower()

    # Validate required columns
    required_columns = ["question", "answer"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    # Remove missing records
    df = df.dropna(subset=["question", "answer"]).copy()

    # Clean text
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    # Remove empty records
    df = df[
        (df["question"] != "") &
        (df["answer"] != "")
    ]

    # Remove duplicate records
    df = df.drop_duplicates(
        subset=["question", "answer"]
    ).reset_index(drop=True)

    # Add category if missing
    if "category" not in df.columns:
        df["category"] = "General"

    df["category"] = df["category"].fillna("General")

    # Generate unique source IDs
    df["id"] = range(1, len(df) + 1)

    if df.empty:
        raise ValueError("The dataset contains no valid records.")

    # Convert records into searchable documents
    df["document"] = df.apply(
        lambda row: (
            f"Category: {row['category']}\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}"
        ),
        axis=1
    )

    return df