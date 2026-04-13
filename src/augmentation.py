"""
augmentation.py
===============
System 3 (S3) — LLM-based data augmentation using GPT-4o.

Strategies (paper §5.3)
------------------------
  1. Back-translation (BT):
       GPT-4o translates English monolingual sentences → Limbum using a
       10-shot in-domain prompt. Preserves tonal diacritics.

  2. Paraphrase (Para):
       GPT-4o generates 2 English paraphrases of each training-set English
       sentence, paired with the original Limbum source.

Quality filter
--------------
  (a) Limbum output must contain at least one Unicode combining diacritic
  (b) Limbum/English token-length ratio ∈ [0.3, 3.0]
  (c) No exact duplicates of existing training pairs

Requirements
------------
  pip install openai
  export OPENAI_API_KEY="sk-..."

Usage
-----
    # Generate all augmented data
    python src/augmentation.py --output_csv data/augmented/augmented.csv

    # Back-translation only (E8 ablation)
    python src/augmentation.py --strategy bt   --output_csv data/augmented/aug_bt.csv

    # Paraphrase only (E8 ablation)
    python src/augmentation.py --strategy para --output_csv data/augmented/aug_para.csv
"""

import argparse
import json
import random
import time
import unicodedata
from pathlib import Path

import pandas as pd

try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False
    print("WARNING: openai package not installed. Run: pip install openai")

ROOT         = Path(__file__).resolve().parent.parent
SPLITS_DIR   = ROOT / "data" / "splits"
AUG_DIR      = ROOT / "data" / "augmented"
MONO_DIR     = ROOT / "data" / "monolingual"   # optional English monolingual data

# GPT-4o settings (paper §5.3)
MODEL_VERSION  = "gpt-4o-2024-08-06"
TEMPERATURE    = 0.3
MAX_TOKENS_BT  = 512
MAX_TOKENS_PP  = 256
N_PARAPHRASES  = 2

# Quality filter constants (paper §5.3)
LEN_RATIO_MIN  = 0.3
LEN_RATIO_MAX  = 3.0
N_FEW_SHOT     = 10
N_BT_TARGETS   = 2_000   # number of back-translation pairs to generate

SEED           = 42


# ── Diacritic check ───────────────────────────────────────────────────────────

def has_combining_diacritic(text: str) -> bool:
    """True if text contains at least one Unicode combining diacritic (Mn/Mc/Me)."""
    for ch in unicodedata.normalize("NFD", text):
        if unicodedata.category(ch).startswith("M"):
            return True
    return False


# ── Quality filter ────────────────────────────────────────────────────────────

def passes_quality_filter(
    lmp: str,
    eng: str,
    existing_set: set[str],
) -> bool:
    """
    Apply three quality filters (paper §5.3):
      (a) Limbum side contains at least one combining diacritic
      (b) Token-length ratio within [LEN_RATIO_MIN, LEN_RATIO_MAX]
      (c) Not an exact duplicate of an existing training pair
    """
    lmp = lmp.strip()
    eng = eng.strip()

    if not lmp or not eng:
        return False

    # (a) diacritic check
    if not has_combining_diacritic(lmp):
        return False

    # (b) length ratio
    lmp_len = len(lmp.split())
    eng_len = len(eng.split())
    if eng_len == 0:
        return False
    ratio = lmp_len / eng_len
    if not (LEN_RATIO_MIN <= ratio <= LEN_RATIO_MAX):
        return False

    # (c) duplicate check (keyed on Limbum side)
    key = unicodedata.normalize("NFC", lmp)
    if key in existing_set:
        return False

    return True


# ── Few-shot prompt construction ──────────────────────────────────────────────

def sample_few_shot_examples(train_df: pd.DataFrame, n: int = N_FEW_SHOT, seed: int = SEED) -> list[dict]:
    """Sample n rows from training data as few-shot examples."""
    rng     = random.Random(seed)
    indices = rng.sample(range(len(train_df)), min(n, len(train_df)))
    return [{"lmp": train_df.iloc[i]["Limbum"], "eng": train_df.iloc[i]["English"]}
            for i in indices]


def build_bt_prompt(few_shot: list[dict], source_english: str) -> list[dict]:
    """
    Build the back-translation prompt for GPT-4o.
    System message explains Limbum orthography; user turn provides few-shot + sentence.
    """
    system_msg = (
        "You are an expert translator for Limbum, a Bantu language spoken in Northwest Cameroon. "
        "Limbum uses the Latin alphabet with tonal diacritics: acute (á), grave (à), circumflex (â), "
        "macron (ā), and special characters ɛ, ɔ, ŋ, and the glottal stop ʼ. "
        "Always preserve these diacritics exactly as they appear in the examples. "
        "Translate the given English sentence into Limbum. Output only the Limbum translation, "
        "nothing else."
    )
    # Build few-shot examples as alternating English→Limbum turns
    messages = [{"role": "system", "content": system_msg}]
    for ex in few_shot:
        messages.append({"role": "user",      "content": ex["eng"]})
        messages.append({"role": "assistant", "content": ex["lmp"]})
    messages.append({"role": "user", "content": source_english})
    return messages


def build_paraphrase_prompt(few_shot: list[dict], source_english: str) -> list[dict]:
    """
    Build the paraphrase prompt for GPT-4o.
    Generates N_PARAPHRASES English paraphrases of source_english.
    """
    system_msg = (
        f"You are a paraphrase generator. Given an English sentence, output exactly "
        f"{N_PARAPHRASES} semantically equivalent paraphrases, one per line. "
        "Preserve the meaning exactly. Do not add explanations or numbering."
    )
    messages = [{"role": "system", "content": system_msg}]
    # One-shot example
    if few_shot:
        ex = few_shot[0]
        messages.append({"role": "user",
                          "content": ex["eng"]})
        messages.append({"role": "assistant",
                          "content": "\n".join([ex["eng"]] * N_PARAPHRASES)})   # trivial demo
    messages.append({"role": "user", "content": source_english})
    return messages


# ── GPT-4o API call with retry ────────────────────────────────────────────────

def call_gpt(client, messages: list[dict], max_tokens: int, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model       = MODEL_VERSION,
                messages    = messages,
                temperature = TEMPERATURE,
                max_tokens  = max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            wait = 2 ** attempt
            print(f"  API error (attempt {attempt+1}/{retries}): {e}. Retrying in {wait}s...")
            time.sleep(wait)
    return None


# ── Back-translation ──────────────────────────────────────────────────────────

def run_back_translation(
    client,
    train_df:    pd.DataFrame,
    target_n:    int          = N_BT_TARGETS,
    mono_path:   Path | None  = None,
) -> pd.DataFrame:
    """
    Translate English monolingual sentences → Limbum.
    Uses monolingual data if available, otherwise samples from training English.
    """
    few_shot = sample_few_shot_examples(train_df)
    existing_lmp = set(unicodedata.normalize("NFC", s) for s in train_df["Limbum"].tolist())

    # English source sentences
    if mono_path and mono_path.exists():
        english_sources = Path(mono_path).read_text(encoding="utf-8").splitlines()
        print(f"Using {len(english_sources):,} monolingual English sentences from {mono_path}")
    else:
        # Fall back to training English; sample without repeating
        english_sources = train_df["English"].sample(frac=1, random_state=SEED).tolist()
        print(f"No monolingual data found. Sampling {len(english_sources):,} from training English.")

    pairs: list[dict] = []
    print(f"Generating up to {target_n} back-translated pairs...")

    for eng in english_sources:
        if len(pairs) >= target_n:
            break
        messages = build_bt_prompt(few_shot, eng)
        lmp      = call_gpt(client, messages, MAX_TOKENS_BT)
        if lmp is None:
            continue
        if passes_quality_filter(lmp, eng, existing_lmp):
            pairs.append({"Limbum": unicodedata.normalize("NFC", lmp.strip()),
                          "English": eng.strip(),
                          "aug_type": "back_translation"})
            existing_lmp.add(unicodedata.normalize("NFC", lmp.strip()))

    print(f"  → {len(pairs):,} back-translated pairs passed quality filter")
    return pd.DataFrame(pairs)


# ── Paraphrase augmentation ───────────────────────────────────────────────────

def run_paraphrase(
    client,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate N_PARAPHRASES English paraphrases per training sentence, paired
    with the original Limbum source (no Limbum generation required).
    """
    few_shot    = sample_few_shot_examples(train_df)
    existing_en = set(train_df["English"].tolist())
    pairs: list[dict] = []

    print(f"Generating paraphrases for {len(train_df):,} training pairs...")

    for _, row in train_df.iterrows():
        messages     = build_paraphrase_prompt(few_shot, row["English"])
        raw_output   = call_gpt(client, messages, MAX_TOKENS_PP)
        if raw_output is None:
            continue

        paraphrases = [p.strip() for p in raw_output.splitlines() if p.strip()][:N_PARAPHRASES]
        for para in paraphrases:
            # Skip if identical to original or already seen
            if para in existing_en:
                continue
            lmp_len = len(row["Limbum"].split())
            eng_len = len(para.split())
            if eng_len == 0:
                continue
            ratio = lmp_len / eng_len
            if not (LEN_RATIO_MIN <= ratio <= LEN_RATIO_MAX):
                continue
            pairs.append({
                "Limbum":  row["Limbum"],
                "English": para,
                "aug_type": "paraphrase",
            })
            existing_en.add(para)

    print(f"  → {len(pairs):,} paraphrase pairs passed quality filter")
    return pd.DataFrame(pairs)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LLM-based data augmentation (S3)")
    parser.add_argument("--strategy", choices=["all", "bt", "para"], default="all",
                        help="'bt' = back-translation only, 'para' = paraphrase only, 'all' = both")
    parser.add_argument("--output_csv", default=str(AUG_DIR / "augmented.csv"))
    parser.add_argument("--bt_n",  type=int, default=N_BT_TARGETS,
                        help="Number of back-translated pairs to generate")
    parser.add_argument("--mono_path", default=None,
                        help="Path to English monolingual text file (one sentence per line)")
    args = parser.parse_args()

    if not _OPENAI_AVAILABLE:
        raise ImportError("Install the openai package: pip install openai")

    from data_loader import load_split_df
    train_df = load_split_df("train")

    client = OpenAI()  # reads OPENAI_API_KEY from environment

    AUG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []

    if args.strategy in ("all", "bt"):
        bt_df = run_back_translation(
            client, train_df,
            target_n  = args.bt_n,
            mono_path = Path(args.mono_path) if args.mono_path else None,
        )
        frames.append(bt_df)
        bt_path = output_path.parent / "aug_bt.csv"
        bt_df.to_csv(bt_path, index=False)
        print(f"Back-translation saved → {bt_path}")

    if args.strategy in ("all", "para"):
        para_df = run_paraphrase(client, train_df)
        frames.append(para_df)
        para_path = output_path.parent / "aug_para.csv"
        para_df.to_csv(para_path, index=False)
        print(f"Paraphrases saved → {para_path}")

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(output_path, index=False)
        print(f"\nCombined augmented data: {len(combined):,} pairs → {output_path}")

        # Save augmentation stats
        stats = combined["aug_type"].value_counts().to_dict()
        stats_path = output_path.parent / "augmentation_stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"Stats → {stats_path}")

    print("\n✓ Augmentation complete.")
    print("Next step: python src/train_nllb.py --variant s3 "
          f"--aug_csv {output_path} --output_dir results/s3_augmented")


if __name__ == "__main__":
    main()
