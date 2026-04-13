#!/usr/bin/env python3
"""
Inference script for Limbum → English translation using a saved NLLB model.

Usage
-----
    # Translate sentences from a file (one Limbum sentence per line):
    python src/inference.py --model_dir results/s2b_lmp/best_model \
                            --input sentences.txt

    # Translate ad-hoc sentences from the command line:
    python src/inference.py --model_dir results/s2b_lmp/best_model \
                            --sentences "Àbòŋ nyə̀ ywē àbè tə̀ mā sē" "M̀bɔ̀ŋ"

    # Translate random samples from the test set (for paper examples):
    python src/inference.py --model_dir results/s2b_lmp/best_model \
                            --test_samples 10

    # Compare S1 vs S2b on the same test samples:
    python src/inference.py --model_dir results/s2b_lmp/best_model \
                            --s1_model_dir results/s1_transformer/best_model \
                            --test_samples 10
"""

import argparse
import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# ── Constants ─────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
ENGLISH_TGT = "eng_Latn"
LMP_TOKEN   = "lmp_Latn"
SWAHILI     = "swh_Latn"
MAX_LEN     = 128
NUM_BEAMS   = 4


def load_model(model_dir: str, variant: str = "s2b"):
    """Load a saved NLLB model + tokenizer from a best_model directory."""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    print(f"Loading model from {model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))

    # Set source language
    if variant == "s2b" and LMP_TOKEN in tokenizer.get_vocab():
        tokenizer.src_lang = LMP_TOKEN
    else:
        tokenizer.src_lang = SWAHILI

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"Model loaded on {device} | src_lang={tokenizer.src_lang}")
    return model, tokenizer, device


def translate(model, tokenizer, device, sentences: list[str]) -> list[str]:
    """Translate a list of Limbum sentences to English."""
    forced_bos_id = tokenizer.convert_tokens_to_ids(ENGLISH_TGT)
    hypotheses = []

    for sent in sentences:
        enc = tokenizer(
            sent,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
        ).to(device)

        with torch.no_grad():
            out = model.generate(
                **enc,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=MAX_LEN,
                num_beams=NUM_BEAMS,
            )
        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        # Clean up SentencePiece spacing artifacts
        decoded = re.sub(r' ([.,!?;:\)\]\}%])', r'\1', decoded).strip()
        hypotheses.append(decoded)

    return hypotheses


def load_test_set():
    """Load the test split from the data loader."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from data_loader import build_dataset_dict
    ds = build_dataset_dict()
    return ds["test"]["Limbum"], ds["test"]["English"]


def main():
    parser = argparse.ArgumentParser(
        description="Translate Limbum → English using a saved NLLB model"
    )
    parser.add_argument(
        "--model_dir", required=True,
        help="Path to saved model directory (e.g. results/s2b_lmp/best_model)"
    )
    parser.add_argument(
        "--variant", default="s2b", choices=["s2a", "s2b"],
        help="Model variant (determines source language token)"
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to a text file with one Limbum sentence per line"
    )
    parser.add_argument(
        "--sentences", nargs="+", default=None,
        help="One or more Limbum sentences to translate"
    )
    parser.add_argument(
        "--test_samples", type=int, default=0,
        help="Number of random test-set examples to translate and compare"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for test sample selection"
    )
    args = parser.parse_args()

    model, tokenizer, device = load_model(args.model_dir, args.variant)

    # ── Mode 1: translate from file ───────────────────────────────────────────
    if args.input:
        sentences = Path(args.input).read_text(encoding="utf-8").strip().splitlines()
        hyps = translate(model, tokenizer, device, sentences)
        print(f"\n{'─'*80}")
        for src, hyp in zip(sentences, hyps):
            print(f"  LMP: {src}")
            print(f"  ENG: {hyp}")
            print()

    # ── Mode 2: translate ad-hoc sentences ────────────────────────────────────
    if args.sentences:
        hyps = translate(model, tokenizer, device, args.sentences)
        print(f"\n{'─'*80}")
        for src, hyp in zip(args.sentences, hyps):
            print(f"  LMP: {src}")
            print(f"  ENG: {hyp}")
            print()

    # ── Mode 3: random test samples with references ──────────────────────────
    if args.test_samples > 0:
        import random
        random.seed(args.seed)

        sources, references = load_test_set()
        n = min(args.test_samples, len(sources))
        indices = sorted(random.sample(range(len(sources)), n))

        sampled_src = [sources[i] for i in indices]
        sampled_ref = [references[i] for i in indices]
        hyps = translate(model, tokenizer, device, sampled_src)

        print(f"\n{'═'*80}")
        print(f"  {n} random test-set examples (seed={args.seed})")
        print(f"{'═'*80}")
        for i, (src, ref, hyp) in enumerate(zip(sampled_src, sampled_ref, hyps)):
            print(f"\n  [{i+1}]")
            print(f"  SRC: {src}")
            print(f"  REF: {ref}")
            print(f"  HYP: {hyp}")
        print()

        # Also output as a markdown table for easy copy-paste into the paper
        print(f"\n{'─'*80}")
        print("Markdown table (copy into paper):\n")
        print("| Source (Limbum) | Reference (English) | S2b Output |")
        print("|----------------|---------------------|------------|")
        for src, ref, hyp in zip(sampled_src, sampled_ref, hyps):
            # Escape pipes in text
            src_e = src.replace("|", "\\|")
            ref_e = ref.replace("|", "\\|")
            hyp_e = hyp.replace("|", "\\|")
            print(f"| *{src_e}* | {ref_e} | {hyp_e} |")


if __name__ == "__main__":
    main()
