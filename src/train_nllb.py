"""
train_nllb.py
=============
Systems S0, S2a, S2b, and S3 — all based on NLLB-200-distilled-600M.

Variants (--variant)
---------------------
  s0    Zero-shot baseline: inference only, no fine-tuning, swh_Latn proxy
  s2a   Fine-tuned with swh_Latn proxy (simplest transfer)
  s2b   Fine-tuned with new lmp_Latn token (avg Swahili+Luganda+Lingala embeddings)
  s3    S2b fine-tuned on augmented training data (run augmentation.py first)

Extra flags
-----------
  --data_fraction   0.1 | 0.25 | 0.5 | 0.75 | 1.0  (learning-curve experiments, E6)
  --nt_only                                          (NT-only experiment, E7)
  --aug_csv         path to augmented data CSV       (S3; default data/augmented/augmented.csv)

Usage
-----
    # Zero-shot baseline
    python src/train_nllb.py --variant s0 --output_dir results/s0_zeroshot

    # S2a: Swahili proxy
    python src/train_nllb.py --variant s2a --output_dir results/s2a_swahili

    # S2b: new lmp_Latn token (primary novel system)
    python src/train_nllb.py --variant s2b --output_dir results/s2b_lmp

    # S2b learning curve (E6)
    python src/train_nllb.py --variant s2b --data_fraction 0.1 --output_dir results/s2b_10pct

    # S2b NT-only (E7)
    python src/train_nllb.py --variant s2b --nt_only --output_dir results/s2b_ntonly

    # S3: augmented
    python src/train_nllb.py --variant s3 --output_dir results/s3_augmented
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)
from tqdm import tqdm

from data_loader import (
    build_dataset_dict,
    build_domain_test_datasets,
    get_learning_curve_subset,
    load_nt_only_train,
)
from evaluation import evaluate_all, print_results_table, save_results

# ── Constants ─────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
RESULTS_DIR   = ROOT / "results"
MODEL_NAME    = "facebook/nllb-200-distilled-600M"
AUG_CSV_DEF   = ROOT / "data" / "augmented" / "augmented.csv"

# Language codes used in NLLB
SWAHILI       = "swh_Latn"   # proxy for S2a
LUGANDA       = "lug_Latn"   # proxy component for S2b
LINGALA       = "lin_Latn"   # proxy component for S2b
ENGLISH_TGT   = "eng_Latn"
LMP_TOKEN     = "lmp_Latn"   # new Limbum language token for S2b

# Training hyperparameters (paper §5.2)
LR            = 5e-5
WARMUP_STEPS  = 500
BATCH_SIZE    = 2           # per-device; effective batch = BATCH_SIZE × GRAD_ACCUM
GRAD_ACCUM    = 8           # gradient accumulation steps (effective batch = 16)
MAX_EPOCHS    = 5
MAX_SRC_LEN   = 128         # data p99 < 60 tokens; 128 is safe with headroom
MAX_TGT_LEN   = 128
NUM_BEAMS     = 4
SEED          = 42

# Help CUDA allocator avoid fragmentation on tight-VRAM GPUs (T4 etc.)
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ── Tokenizer helpers ─────────────────────────────────────────────────────────

def load_tokenizer(src_lang: str):
    """Load NLLB tokenizer with given source language."""
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=src_lang)
    return tok


def add_lmp_latn_token(tokenizer, model) -> int:
    """
    S2b: add lmp_Latn as a new special token and initialise its embedding by
    averaging the embeddings of swh_Latn, lug_Latn, and lin_Latn (paper §5.2).

    Returns the new token's ID.
    """
    # Check if already added (idempotent)
    if LMP_TOKEN in tokenizer.get_vocab():
        return tokenizer.convert_tokens_to_ids(LMP_TOKEN)

    # Fast tokenizer backends don't expose .additional_special_tokens directly;
    # use add_special_tokens with just the new token instead.
    tokenizer.add_special_tokens({"additional_special_tokens": [LMP_TOKEN]})
    model.resize_token_embeddings(len(tokenizer))

    new_id  = tokenizer.convert_tokens_to_ids(LMP_TOKEN)
    swh_id  = tokenizer.convert_tokens_to_ids(SWAHILI)
    lug_id  = tokenizer.convert_tokens_to_ids(LUGANDA)
    lin_id  = tokenizer.convert_tokens_to_ids(LINGALA)

    # Shared embedding matrix (encoder + decoder tied in NLLB)
    with torch.no_grad():
        emb = model.model.shared.weight
        avg = (emb[swh_id] + emb[lug_id] + emb[lin_id]) / 3.0
        emb[new_id].copy_(avg)
        # Also update lm_head if it is not tied
        if model.lm_head.weight.data_ptr() != emb.data_ptr():
            model.lm_head.weight.data[new_id].copy_(avg)

    print(f"Added {LMP_TOKEN} (id={new_id}) — embedding avg of "
          f"{SWAHILI}({swh_id}), {LUGANDA}({lug_id}), {LINGALA}({lin_id})")
    return new_id


# ── Tokenisation ──────────────────────────────────────────────────────────────

def make_tokenize_fn(tokenizer):
    def tokenize(examples):
        model_inputs = tokenizer(
            examples["Limbum"],
            text_target=examples["English"],
            max_length=MAX_SRC_LEN,
            truncation=True,
            padding=False,
        )
        return model_inputs
    return tokenize


# ── compute_metrics ───────────────────────────────────────────────────────────

def make_compute_metrics(tokenizer):
    from evaluation import compute_chrf2pp

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return {"chrf2pp": compute_chrf2pp(decoded_preds, decoded_labels)}

    return compute_metrics


# ── Generation ────────────────────────────────────────────────────────────────

def generate_translations(model, tokenizer, sources: list[str], device, batch_size=4) -> list[str]:
    forced_bos_id = tokenizer.convert_tokens_to_ids(ENGLISH_TGT)
    model.eval()
    hypotheses: list[str] = []

    for i in tqdm(range(0, len(sources), batch_size), desc="Generating"):
        batch = sources[i : i + batch_size]
        enc   = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SRC_LEN,
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=MAX_TGT_LEN,
                num_beams=NUM_BEAMS,
            )
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        # remove sentencepiece space-before-punctuation artifacts
        import re as _re
        decoded = [_re.sub(r' ([.,!?;:\)\]\}%])', r'\1', d).strip() for d in decoded]
        hypotheses.extend(decoded)
    return hypotheses


# ── Zero-shot baseline (S0) ───────────────────────────────────────────────────

def run_zero_shot(output_dir: Path) -> None:
    """S0: NLLB-200 inference only, no fine-tuning, swh_Latn proxy."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(src_lang=SWAHILI)
    model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

    results: list[dict] = []
    domain_tests = build_domain_test_datasets()

    for split_name, ds in [
        ("test_combined",  build_dataset_dict()["test"]),
        ("test_nt",        domain_tests["nt"]),
        ("test_dict",      domain_tests["dict"]),
    ]:
        hyps = generate_translations(model, tokenizer, ds["Limbum"], device)
        r    = evaluate_all(hyps, ds["English"], system_name=f"S0 ({split_name})", bootstrap=True)
        results.append(r)
        (output_dir / f"hypotheses_{split_name}.txt").write_text("\n".join(hyps), encoding="utf-8")

    print_results_table(results)
    save_results(results, RESULTS_DIR / "s0_zeroshot_results.json")
    print(f"✓ S0 complete → {output_dir}")


# ── Fine-tuning (S2a, S2b, S3) ───────────────────────────────────────────────

def run_finetune(args: argparse.Namespace) -> None:
    set_seed(SEED)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Variant: {args.variant}")

    # ── Source language token ─────────────────────────────────────────────────
    src_lang = LMP_TOKEN if args.variant in ("s2b", "s3") else SWAHILI

    tokenizer = load_tokenizer(src_lang=SWAHILI)   # load with swh first; lmp added below
    model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    if args.variant in ("s2b", "s3"):
        add_lmp_latn_token(tokenizer, model)
        tokenizer.src_lang = LMP_TOKEN   # switch to Limbum after adding

    model.to(device)

    # ── Data ──────────────────────────────────────────────────────────────────
    if args.nt_only:
        train_df = load_nt_only_train()
        print(f"NT-only training: {len(train_df):,} pairs")
    elif args.data_fraction < 1.0:
        train_df = get_learning_curve_subset(args.data_fraction)
        print(f"Learning-curve subset ({int(args.data_fraction*100)}%): {len(train_df):,} pairs")
    else:
        train_df = None  # load full train split

    aug_csv = Path(args.aug_csv) if args.variant == "s3" else None
    datasets = build_dataset_dict(train_df=train_df, aug_csv=aug_csv)

    tokenize_fn = make_tokenize_fn(tokenizer)
    tokenized   = {
        split: datasets[split].map(tokenize_fn, batched=True, remove_columns=["Limbum", "English"])
        for split in ("train", "dev", "test")
    }

    # ── Trainer ───────────────────────────────────────────────────────────────
    # Derive a unique label from output_dir so S3 variants don't overwrite each other
    if args.data_fraction < 1.0:
        label = f"s2b_lc{int(args.data_fraction*100)}"
    elif args.nt_only:
        label = "s2b_ntonly"
    elif args.variant == "s3":
        label = Path(args.output_dir).name   # e.g. "s3_bt", "s3_para", "s3_all"
    else:
        label = args.variant                  # "s2a" or "s2b"

    training_args = Seq2SeqTrainingArguments(
        output_dir                  = str(output_dir),
        eval_strategy               = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "chrf2pp",
        greater_is_better           = True,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM,
        gradient_checkpointing      = True,
        learning_rate               = LR,
        warmup_steps                = WARMUP_STEPS,
        num_train_epochs            = MAX_EPOCHS,
        predict_with_generate       = True,
        generation_max_length       = MAX_TGT_LEN,
        generation_num_beams        = NUM_BEAMS,
        fp16                        = torch.cuda.is_available(),
        logging_steps               = 100,
        report_to                   = "none",
        seed                        = SEED,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    trainer = Seq2SeqTrainer(
        model           = model,
        args            = training_args,
        train_dataset   = tokenized["train"],
        eval_dataset    = tokenized["dev"],
        data_collator   = data_collator,
        compute_metrics = make_compute_metrics(tokenizer),
        callbacks       = [EarlyStoppingCallback(early_stopping_patience=3)],
    )

    print(f"\n── Training {args.variant.upper()} ──")
    trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n── Evaluating ──")
    results: list[dict] = []
    domain_tests = build_domain_test_datasets()

    for split_name, ds in [
        ("test_combined", datasets["test"]),
        ("test_nt",       domain_tests["nt"]),
        ("test_dict",     domain_tests["dict"]),
    ]:
        hyps = generate_translations(model, tokenizer, ds["Limbum"], device)
        r    = evaluate_all(hyps, ds["English"], system_name=f"{label} ({split_name})", bootstrap=True)
        results.append(r)
        (output_dir / f"hypotheses_{split_name}.txt").write_text("\n".join(hyps), encoding="utf-8")

    print_results_table(results)
    save_results(results, RESULTS_DIR / f"{label}_results.json")
    print(f"\n✓ {args.variant.upper()} complete → {output_dir}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train NLLB-200 variants for Limbum–English MT")
    parser.add_argument("--variant",       choices=["s0","s2a","s2b","s3"], default="s2b")
    parser.add_argument("--output_dir",    default="results/s2b_lmp")
    parser.add_argument("--data_fraction", type=float, default=1.0,
                        help="Fraction of training data (0.1/0.25/0.5/0.75/1.0) for learning curve")
    parser.add_argument("--nt_only",       action="store_true",
                        help="Train on NT-domain pairs only (E7)")
    parser.add_argument("--aug_csv",       default=str(AUG_CSV_DEF),
                        help="Path to augmented data CSV (used when --variant s3)")
    args = parser.parse_args()

    if args.variant == "s0":
        run_zero_shot(Path(args.output_dir))
    else:
        run_finetune(args)


if __name__ == "__main__":
    main()
