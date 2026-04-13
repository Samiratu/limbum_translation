"""
train_transformer.py
====================
System 1 (S1): Transformer encoder-decoder trained from scratch on Limbum–English.

Architecture (paper §5.1)
--------------------------
  BartForConditionalGeneration  (standard Transformer enc-dec)
  encoder_layers = decoder_layers = 6
  d_model = 256,  attention_heads = 4,  FFN_dim = 512,  dropout = 0.3
  Joint BPE vocabulary, 8,000 merge operations

Usage
-----
    # 1. Run preprocessing first:
    python src/preprocessing.py

    # 2. Train S1:
    python src/train_transformer.py --output_dir results/s1_transformer
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    PreTrainedTokenizerFast,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from data_loader import build_dataset_dict, build_domain_test_datasets
from evaluation import evaluate_all, print_results_table, save_results

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
BPE_PATH  = ROOT / "data" / "splits" / "bpe_tokenizer" / "tokenizer.json"
RESULTS   = ROOT / "results"

# ── Hyperparameters (paper §5.1 + §6.1) ──────────────────────────────────────
MAX_SRC_LEN  = 256
MAX_TGT_LEN  = 256
BATCH_SIZE   = 16
LR           = 5e-4       # higher LR for training from scratch vs fine-tuning
WARMUP_STEPS = 500
MAX_EPOCHS   = 20         # longer budget; early stopping keeps this safe
SEED         = 42
NUM_BEAMS    = 4


# ── Tokenizer ─────────────────────────────────────────────────────────────────

def build_tokenizer() -> PreTrainedTokenizerFast:
    """Wrap the BPE tokenizer trained by preprocessing.py as a HuggingFace tokenizer."""
    if not BPE_PATH.exists():
        raise FileNotFoundError(f"{BPE_PATH} not found. Run src/preprocessing.py first.")
    fast = Tokenizer.from_file(str(BPE_PATH))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=fast,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    return tokenizer


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(tokenizer: PreTrainedTokenizerFast) -> BartForConditionalGeneration:
    """Instantiate a small BART from scratch matching paper §5.1 specs."""
    config = BartConfig(
        vocab_size              = tokenizer.vocab_size,
        max_position_embeddings = 512,
        encoder_layers          = 6,
        decoder_layers          = 6,
        encoder_attention_heads = 4,
        decoder_attention_heads = 4,
        d_model                 = 256,
        encoder_ffn_dim         = 512,
        decoder_ffn_dim         = 512,
        dropout                 = 0.3,
        attention_dropout       = 0.1,
        pad_token_id            = tokenizer.pad_token_id,
        bos_token_id            = tokenizer.bos_token_id,
        eos_token_id            = tokenizer.eos_token_id,
        decoder_start_token_id  = tokenizer.bos_token_id,
        forced_eos_token_id     = tokenizer.eos_token_id,
    )
    model = BartForConditionalGeneration(config)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"S1 model parameters: {n_params:,}")
    return model


# ── Tokenisation ──────────────────────────────────────────────────────────────

def make_tokenize_fn(tokenizer: PreTrainedTokenizerFast):
    def tokenize(examples):
        model_inputs = tokenizer(
            examples["Limbum"],
            max_length=MAX_SRC_LEN,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=examples["English"],
            max_length=MAX_TGT_LEN,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    return tokenize


def tokenize_dataset(raw: Dataset, tokenizer: PreTrainedTokenizerFast) -> Dataset:
    return raw.map(
        make_tokenize_fn(tokenizer),
        batched=True,
        remove_columns=["Limbum", "English"],
    )


# ── compute_metrics for Trainer ───────────────────────────────────────────────

def make_compute_metrics(tokenizer: PreTrainedTokenizerFast):
    from evaluation import compute_chrf2pp

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        # Replace -100 (padding sentinels) with pad_token_id before decoding
        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return {"chrf2pp": compute_chrf2pp(decoded_preds, decoded_labels)}

    return compute_metrics


# ── Generation helper ─────────────────────────────────────────────────────────

def generate_translations(
    model:     BartForConditionalGeneration,
    tokenizer: PreTrainedTokenizerFast,
    sources:   list[str],
    device:    torch.device,
    batch_size: int = 32,
) -> list[str]:
    model.eval()
    hypotheses: list[str] = []
    for i in range(0, len(sources), batch_size):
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
                max_new_tokens=MAX_TGT_LEN,
                num_beams=NUM_BEAMS,
            )
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        import re as _re
        decoded = [_re.sub(r' ([.,!?;:\)\]\}%])', r'\1', d).strip() for d in decoded]
        hypotheses.extend(decoded)
    return hypotheses


# ── Main ───────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    set_seed(SEED)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\n── Loading data ──")
    datasets = build_dataset_dict()
    domain_tests = build_domain_test_datasets()

    # ── Tokenizer & model ─────────────────────────────────────────────────────
    print("\n── Building tokenizer & model ──")
    tokenizer = build_tokenizer()
    model     = build_model(tokenizer)
    model.to(device)

    # ── Tokenise datasets ─────────────────────────────────────────────────────
    tokenized = {
        split: tokenize_dataset(datasets[split], tokenizer)
        for split in ("train", "dev", "test")
    }

    # ── Training ──────────────────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir                  = str(output_dir),
        eval_strategy               = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "chrf2pp",
        greater_is_better           = True,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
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
        model          = model,
        args           = training_args,
        train_dataset  = tokenized["train"],
        eval_dataset   = tokenized["dev"],
        data_collator  = data_collator,
        compute_metrics= make_compute_metrics(tokenizer),
        callbacks      = [EarlyStoppingCallback(early_stopping_patience=3)],
    )

    print("\n── Training S1 ──")
    trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n── Evaluating ──")
    results: list[dict] = []

    for split_name, split_df_name in [
        ("test",      "test"),
        ("test_nt",   "test_nt"),
        ("test_dict", "test_dict"),
    ]:
        if split_name == "test":
            ds = datasets["test"]
        else:
            ds = domain_tests["nt" if "nt" in split_name else "dict"]

        sources    = ds["Limbum"]
        references = ds["English"]
        hypotheses = generate_translations(model, tokenizer, sources, device)

        tag = f"S1 ({split_name})"
        r   = evaluate_all(hypotheses, references, system_name=tag, bootstrap=True)
        results.append(r)

        # Save hypotheses
        hyp_path = output_dir / f"hypotheses_{split_name}.txt"
        hyp_path.write_text("\n".join(hypotheses), encoding="utf-8")

    print_results_table(results)
    save_results(results, RESULTS / "s1_results.json")
    print(f"\n✓ S1 complete. Outputs → {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train S1: Transformer from scratch")
    parser.add_argument(
        "--output_dir", default="results/s1_transformer",
        help="Directory for checkpoints and evaluation output",
    )
    main(parser.parse_args())
