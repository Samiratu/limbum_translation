"""
preprocessing.py
================
Data loading, Unicode normalisation, stratified splitting, and BPE tokenizer
training for Limbum–English MT.

Usage
-----
    python src/preprocessing.py

Outputs (written to data/splits/)
----------------------------------
    train.csv / dev.csv / test.csv         – full DataFrames with 'Limbum', 'English', 'domain'
    train.lmp / train.en                   – plain-text parallel files for BPE training
    dev.lmp / dev.en
    test.lmp / test.en
    test_nt.lmp / test_nt.en               – NT-domain subset of test
    test_dict.lmp / test_dict.en           – Dict-domain subset of test
    split_metadata.json
    bpe_tokenizer/tokenizer.json           – joint BPE tokenizer for S1 (Transformer)
"""

import json
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFC as NFC_Normalizer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
NT_PATH   = ROOT / "data" / "processed" / "nt_cleaned.csv"
DICT_PATH = ROOT / "data" / "processed" / "limbum_dictionary_cleaned.csv"
SPLITS_DIR = ROOT / "data" / "splits"
BPE_DIR    = SPLITS_DIR / "bpe_tokenizer"

# ── Constants ──────────────────────────────────────────────────────────────────
SEED       = 42
BPE_VOCAB  = 8_000          # joint BPE merge operations (paper §5.1)
MAX_LEN    = 512            # discard sentence pairs longer than this (tokens)

# Special tokens used by both the BPE tokenizer and the BART model (S1)
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def nfc(text: str) -> str:
    """Unicode NFC normalisation — essential for combining diacritics."""
    return unicodedata.normalize("NFC", text)


def load_corpora() -> pd.DataFrame:
    """Load both corpora, normalise, tag with domain, return combined DataFrame."""
    df_nt = pd.read_csv(NT_PATH)
    df_nt = df_nt[["Limbum", "English"]].copy()
    df_nt["domain"] = "nt"

    df_dict = pd.read_csv(DICT_PATH)
    # Dictionary may carry extra columns (index, len cols) — keep only text
    df_dict = df_dict[["Limbum", "English"]].copy()
    df_dict["domain"] = "dict"

    df = pd.concat([df_nt, df_dict], ignore_index=True)

    # Drop empty / NaN rows
    df = df.dropna(subset=["Limbum", "English"])
    df["Limbum"]  = df["Limbum"].str.strip()
    df["English"] = df["English"].str.strip()
    df = df[(df["Limbum"] != "") & (df["English"] != "")]

    # NFC-normalise every cell
    df["Limbum"]  = df["Limbum"].apply(nfc)
    df["English"] = df["English"].apply(nfc)

    print(f"Loaded {len(df):,} pairs  "
          f"(NT: {(df.domain=='nt').sum():,} | Dict: {(df.domain=='dict').sum():,})")
    return df.reset_index(drop=True)


def stratified_split(
    df: pd.DataFrame,
    train_frac: float = 0.80,
    dev_frac:   float = 0.10,
    test_frac:  float = 0.10,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 80/10/10 split by domain."""
    assert abs(train_frac + dev_frac + test_frac - 1.0) < 1e-6
    train_df, temp_df = train_test_split(
        df, test_size=(dev_frac + test_frac), stratify=df["domain"], random_state=seed
    )
    relative_test = test_frac / (dev_frac + test_frac)
    dev_df, test_df = train_test_split(
        temp_df, test_size=relative_test, stratify=temp_df["domain"], random_state=seed
    )
    for name, part in [("Train", train_df), ("Dev", dev_df), ("Test", test_df)]:
        print(f"  {name:5s}: {len(part):,}  "
              f"(NT: {(part.domain=='nt').sum():,} | Dict: {(part.domain=='dict').sum():,})")
    return (
        train_df.reset_index(drop=True),
        dev_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def write_parallel_files(df: pd.DataFrame, prefix: str, out_dir: Path) -> None:
    """Write .lmp and .en plain-text files for a split."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{prefix}.lmp", "w", encoding="utf-8") as fs, \
         open(out_dir / f"{prefix}.en",  "w", encoding="utf-8") as ft:
        for _, row in df.iterrows():
            fs.write(row["Limbum"]  + "\n")
            ft.write(row["English"] + "\n")


def train_bpe_tokenizer(train_df: pd.DataFrame, vocab_size: int = BPE_VOCAB) -> Tokenizer:
    """
    Train a joint Limbum+English BPE tokenizer on the training split.
    Saved to BPE_DIR/tokenizer.json.
    """
    BPE_DIR.mkdir(parents=True, exist_ok=True)
    corpus_path = BPE_DIR / "combined_train.txt"

    with open(corpus_path, "w", encoding="utf-8") as f:
        for _, row in train_df.iterrows():
            f.write(nfc(row["Limbum"])  + "\n")
            f.write(nfc(row["English"]) + "\n")

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.normalizer    = NFC_Normalizer()
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    tokenizer.train(files=[str(corpus_path)], trainer=trainer)

    out_path = BPE_DIR / "tokenizer.json"
    tokenizer.save(str(out_path))
    print(f"BPE tokenizer trained: actual vocab size = {tokenizer.get_vocab_size():,}")
    print(f"Saved → {out_path}")
    return tokenizer


def get_learning_curve_subsets(
    train_df: pd.DataFrame,
    fractions: tuple = (0.10, 0.25, 0.50, 0.75, 1.00),
    seed: int = SEED,
) -> dict[float, pd.DataFrame]:
    """
    Return stratified subsets of training data for learning-curve experiments (E6).
    Keys are the fraction values; value is the subset DataFrame.
    """
    subsets: dict[float, pd.DataFrame] = {}
    print("Learning-curve subset sizes:")
    for frac in fractions:
        if frac >= 1.0:
            subsets[frac] = train_df
        else:
            subset, _ = train_test_split(
                train_df,
                train_size=frac,
                stratify=train_df["domain"],
                random_state=seed,
            )
            subsets[frac] = subset.reset_index(drop=True)
        print(f"  {int(frac*100):3d}%  →  {len(subsets[frac]):,} pairs")
    return subsets


def save_metadata(
    train_df: pd.DataFrame,
    dev_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
) -> dict:
    meta = {
        split_name: {
            "total": len(df),
            "nt":   int((df.domain == "nt").sum()),
            "dict": int((df.domain == "dict").sum()),
        }
        for split_name, df in [("train", train_df), ("dev", dev_df), ("test", test_df)]
    }
    out = SPLITS_DIR / "split_metadata.json"
    with open(out, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved → {out}")
    return meta


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    print("── Loading corpora ──────────────────────────────")
    df = load_corpora()

    print("\n── Splitting ─────────────────────────────────────")
    train_df, dev_df, test_df = stratified_split(df)

    print("\n── Writing split files ───────────────────────────")
    for prefix, part in [("train", train_df), ("dev", dev_df), ("test", test_df)]:
        write_parallel_files(part, prefix, SPLITS_DIR)
        part.to_csv(SPLITS_DIR / f"{prefix}.csv", index=False)

    # Domain-stratified test subsets for domain-disaggregated evaluation
    for domain, prefix in [("nt", "test_nt"), ("dict", "test_dict")]:
        subset = test_df[test_df.domain == domain].reset_index(drop=True)
        write_parallel_files(subset, prefix, SPLITS_DIR)
        subset.to_csv(SPLITS_DIR / f"{prefix}.csv", index=False)
        print(f"  {prefix}: {len(subset):,} pairs")

    save_metadata(train_df, dev_df, test_df)

    print("\n── Training BPE tokenizer ────────────────────────")
    train_bpe_tokenizer(train_df)

    print("\n── Learning-curve subset info ────────────────────")
    get_learning_curve_subsets(train_df)

    print("\n✓ Preprocessing complete. Outputs → data/splits/")


if __name__ == "__main__":
    main()
