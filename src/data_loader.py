import os
import pandas as pd
from huggingface_hub import hf_hub_download

token = os.getenv("HF_TOKEN")

# dic_path = hf_hub_download(
#     repo_id="ruzivo/limbum_english_sentences", 
#     repo_type="dataset",
#     filename="english_limbum_dictionary.tsv"
#     )

# nt_path =hf_hub_download(
#     repo_id="ruzivo/english_limbum_new_testament", 
#     repo_type="dataset",
#     filename="english_limbum_new_testament.tsv"
#     )

# # Load into pandas
# df_dic = pd.read_csv(dic_path, sep="\t")
# df_nt = pd.read_csv(nt_path, sep="\t")

# # Inspect first 5 rows
# print("\nDictionary dataset:")
# print(df_dic.head())

# print("\nNew Testament dataset:")
# print(df_nt.head())

# # Ensure folder exists
# os.makedirs("data/raw", exist_ok=True)

# # Save locally
# df_dic.to_csv("data/raw/limbum_dictionary.tsv", sep="\t", index=False)
# df_nt.to_csv("data/raw/new_testament.tsv", sep="\t", index=False)


def download_and_load(repo_id, filename):
    print(f"\nDownloading {filename} from {repo_id}...")

    path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename
    )

    df = pd.read_csv(path, sep="\t")

    print("Columns:", df.columns.tolist())
    print(df.head())

    return df


def main():
    # limbum dictionaly dataset
    df_dic = download_and_load(
        "ruzivo/limbum_english_sentences",
        "english_limbum_dictionary.tsv"
    )

    # limbum new testament dataet
    df_nt = download_and_load(
        "ruzivo/english_limbum_new_testament",
        "english_limbum_new_testament.tsv"
    )

    # Ensure folder exists
    os.makedirs("data/raw", exist_ok=True)

    # Save data to locally.
    df_dic.to_csv("data/raw/limbum_dictionary.tsv", sep="\t", index=False)
    df_nt.to_csv("data/raw/new_testament.tsv", sep="\t", index=False)

    print("\nDatasets saved successfully.")


if __name__ == "__main__":
    main()


# =============================================================================
# Split-loading utilities (used by train_transformer.py, train_nllb.py)
# =============================================================================

from pathlib import Path
from typing import Optional

from datasets import Dataset, DatasetDict

ROOT       = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "splits"


def load_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def load_split_df(prefix: str) -> pd.DataFrame:
    """Load a split CSV (columns: Limbum, English, domain)."""
    path = SPLITS_DIR / f"{prefix}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/preprocessing.py first.")
    return pd.read_csv(path)


def load_nt_only_train() -> pd.DataFrame:
    """NT-domain rows only — for the NT-only training experiment (E7)."""
    df = load_split_df("train")
    return df[df["domain"] == "nt"].reset_index(drop=True)


def get_learning_curve_subset(frac: float, seed: int = 42) -> pd.DataFrame:
    """Stratified subset of training data for learning-curve experiments (E6)."""
    from sklearn.model_selection import train_test_split
    df = load_split_df("train")
    if frac >= 1.0:
        return df
    subset, _ = train_test_split(
        df, train_size=frac, stratify=df["domain"], random_state=seed
    )
    return subset.reset_index(drop=True)


def df_to_hf_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset.from_dict({"Limbum": df["Limbum"].tolist(),
                               "English": df["English"].tolist()})


def build_dataset_dict(
    train_df: Optional[pd.DataFrame] = None,
    aug_csv:  Optional[Path]         = None,
) -> DatasetDict:
    """
    Build train/dev/test DatasetDict.

    Args:
        train_df : override training DataFrame (learning curve, NT-only, etc.).
        aug_csv  : path to augmented CSV to append to training split (S3).
    """
    if train_df is None:
        train_df = load_split_df("train")

    if aug_csv is not None and Path(aug_csv).exists():
        aug_df   = pd.read_csv(aug_csv)
        train_df = pd.concat([train_df, aug_df[["Limbum", "English"]]], ignore_index=True)
        print(f"Training set after augmentation: {len(train_df):,} pairs")

    return DatasetDict({
        "train": df_to_hf_dataset(train_df),
        "dev":   df_to_hf_dataset(load_split_df("dev")),
        "test":  df_to_hf_dataset(load_split_df("test")),
    })


def build_domain_test_datasets() -> dict[str, Dataset]:
    """{'nt': Dataset, 'dict': Dataset} for domain-disaggregated evaluation."""
    return {
        "nt":   df_to_hf_dataset(load_split_df("test_nt")),
        "dict": df_to_hf_dataset(load_split_df("test_dict")),
    }


# Guard to prevent the stray `if __name__ == "__main__":` from running twice
# (the original block above already has main())
    main()