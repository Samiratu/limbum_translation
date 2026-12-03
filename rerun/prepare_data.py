"""
prepare_data.py
===============
Writes the corrected Limbum–English splits in the format the existing repo expects
(data/splits/{train,dev,test,test_nt,test_dict}.csv with columns Limbum, English, domain).

Source: data/unicode_block_split.csv from the tone-paper release
(github.com/SammyGbabs/limbum-tone-mt, data/split.csv):
  * New Testament converted from the legacy 8-bit font encoding to Unicode
    (á→ɛ, ú→ʉ, ñ→ŋ, tone glyphs attached to their vowels), 13 mixed-encoding verses removed
  * New Testament split into 20 contiguous verse blocks (16 train / 2 dev / 2 test),
    dictionary split randomly 80/10/10, seed 0
  * 8,829 pairs: train 7,062 / dev 884 / test 883

Usage (from the repo root):
    python rerun/prepare_data.py --repo_root .
    python rerun/prepare_data.py --repo_root . --bpe     # also rebuild the BPE tokenizer for S1
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC_CSV = HERE / "data" / "unicode_block_split.csv"

LEGACY_CHARS = set("áúñÁÚÑ")
UNICODE_CHARS = set("ɛʉŋƐɄŊ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", default=".", help="root of the limbum_translation repo")
    ap.add_argument("--bpe", action="store_true", help="also train the S1 BPE tokenizer")
    args = ap.parse_args()

    root = Path(args.repo_root).resolve()
    out = root / "data" / "splits"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SRC_CSV)
    df = df.rename(columns={"lmp": "Limbum", "eng": "English", "source": "domain"})
    df["Limbum"] = df["Limbum"].map(lambda s: unicodedata.normalize("NFC", s))

    # sanity: no legacy-encoded letters left, Unicode letters present
    text = "".join(df["Limbum"])
    n_legacy = sum(text.count(c) for c in LEGACY_CHARS)
    n_uni = sum(text.count(c) for c in UNICODE_CHARS)
    assert n_legacy == 0, f"{n_legacy} legacy-encoded characters found"
    assert n_uni > 0, "no ɛ/ʉ/ŋ found — wrong file?"

    meta = {}
    for split in ("train", "dev", "test"):
        part = df[df["split"] == split][["Limbum", "English", "domain"]].reset_index(drop=True)
        part.to_csv(out / f"{split}.csv", index=False)
        meta[split] = {"total": len(part),
                       "nt": int((part.domain == "nt").sum()),
                       "dict": int((part.domain == "dict").sum())}
    test = df[df["split"] == "test"]
    for dom in ("nt", "dict"):
        test[test.domain == dom][["Limbum", "English", "domain"]].reset_index(drop=True) \
            .to_csv(out / f"test_{dom}.csv", index=False)

    meta["source"] = "limbum-tone-mt data/split.csv (Unicode, contiguous NT blocks)"
    (out / "split_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    if args.bpe:
        sys.path.insert(0, str(root / "src"))
        from preprocessing import train_bpe_tokenizer  # existing repo code
        train_bpe_tokenizer(df[df["split"] == "train"])

    print(f"Splits written to {out}")


if __name__ == "__main__":
    main()
