"""
train_init.py
=============
Limbum→English fine-tuning of NLLB-200-distilled-600M with a new `lmp_Latn` source-language
token, comparing ways of initialising that token's embedding. Every run uses exactly the same
data, schedule and decoding; only the initial embedding vector differs.

Initialisations (--init)
------------------------
  random            N(0, σ²), σ = std of the existing embedding matrix
  single:<code>     copy of one NLLB language token, e.g. single:swh_Latn
  avg:<c1>,<c2>,..  mean of several NLLB language tokens, e.g. avg:swh_Latn,lug_Latn,lin_Latn
  reuse:<code>      no new token; tag Limbum with an existing token (the arXiv S2a setup)
  zeroshot          no training; tag Limbum as swh_Latn and translate (S0)

Usage (Colab, from the repo root, after `python rerun/prepare_data.py --repo_root .`)
------------------------------------------------------------------------------
  python rerun/train_init.py --name avg3 --init avg:swh_Latn,lug_Latn,lin_Latn --seed 1
  python rerun/train_init.py --name random --init random --seed 2
  python rerun/train_init.py --name swh --init single:swh_Latn --seed 3
  python rerun/train_init.py --name s0 --init zeroshot --seed 1

Outputs: <out_root>/<name>_seed<k>/{test_hyp.txt, dev_hyp.txt, meta.json}
Checkpoints: <ckpt_dir>/<name>_seed<k>/checkpoint-*. If a run is restarted with the same
--ckpt_dir, it resumes from the last saved epoch. Use --keep_ckpt to keep them afterwards,
or --save_model to keep only the final best model (~2.5 GB, no optimizer state).
Copy each run folder to the shared Drive folder when it finishes.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sacrebleu.metrics import BLEU, CHRF
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"
LMP = "lmp_Latn"
ENG = "eng_Latn"

# Same hyperparameters as the arXiv version (§5.2), no freeze phase (the released code never had one)
LR = 5e-5
WARMUP_STEPS = 500
BATCH_SIZE = 2
GRAD_ACCUM = 8          # effective batch 16
MAX_EPOCHS = 5
PATIENCE = 2            # epochs without dev chrF2++ gain
MAX_LEN = 128
DEV_BEAMS = 1           # greedy for per-epoch dev selection (speed)
TEST_BEAMS = 4          # beam 4 for the reported test outputs

CHRF_METRIC = CHRF(word_order=2, beta=2)
BLEU_METRIC = BLEU(tokenize="13a", lowercase=True, smooth_method="exp")


def detok(s: str) -> str:
    s = re.sub(r" +", " ", s)
    s = re.sub(r" ([.,!?;:\)\]\}%])", r"\1", s)
    return s.strip()


# ── Embedding initialisation ──────────────────────────────────────────────────

def add_lmp_token(tokenizer, model, init: str, seed: int) -> dict:
    """Add lmp_Latn and initialise its embedding. Returns info for meta.json."""
    tokenizer.add_special_tokens({"additional_special_tokens": [LMP]})
    try:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    except TypeError:  # older transformers
        model.resize_token_embeddings(len(tokenizer))
    new_id = tokenizer.convert_tokens_to_ids(LMP)
    emb = model.get_input_embeddings().weight

    with torch.no_grad():
        if init == "random":
            g = torch.Generator().manual_seed(seed)
            sigma = emb[:new_id].float().std().item()
            vec = torch.randn(emb.shape[1], generator=g) * sigma
            sources = []
        else:
            kind, codes = init.split(":", 1)
            sources = codes.split(",")
            ids = tokenizer.convert_tokens_to_ids(sources)
            unk = tokenizer.unk_token_id
            bad = [c for c, i in zip(sources, ids) if i is None or i == unk]
            if bad:
                raise ValueError(f"not NLLB language tokens: {bad}")
            if kind == "single" and len(ids) != 1:
                raise ValueError("single: takes exactly one code")
            vec = emb[ids].float().mean(dim=0)
        emb[new_id].copy_(vec.to(emb.dtype))
        out = model.get_output_embeddings()
        if out is not None and out.weight.data_ptr() != emb.data_ptr():
            out.weight[new_id].copy_(vec.to(out.weight.dtype))

    # nearest existing language tokens to the new vector (for the analysis section)
    lang_tokens = sorted(t for t in tokenizer.get_vocab()
                         if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", t) and t != LMP)
    lang_ids = tokenizer.convert_tokens_to_ids(lang_tokens)
    with torch.no_grad():
        sims = torch.nn.functional.cosine_similarity(
            emb[lang_ids].float(), emb[new_id].float().unsqueeze(0), dim=1)
    top = sims.topk(5)
    nearest = [(lang_tokens[i], round(v, 4)) for v, i in zip(top.values.tolist(), top.indices.tolist())]
    return {"new_token_id": new_id, "init_sources": sources,
            "init_norm": round(emb[new_id].float().norm().item(), 4),
            "nearest_lang_tokens": nearest}


# ── Data ──────────────────────────────────────────────────────────────────────

def load_split(splits_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(splits_dir / f"{name}.csv")


def make_encoder(tokenizer, src_id: int):
    """Tokenise with NLLB's format, then put our source-language id in position 0.
    Done by hand so it works for a token added after loading, in any transformers version."""
    tokenizer.src_lang = ENG   # placeholder tag, overwritten below
    tokenizer.tgt_lang = ENG
    placeholder = tokenizer.convert_tokens_to_ids(ENG)

    def encode(batch):
        enc = tokenizer(batch["Limbum"], text_target=batch["English"],
                        max_length=MAX_LEN, truncation=True)
        for ids in enc["input_ids"]:
            assert ids[0] == placeholder, "unexpected NLLB tokenizer layout (legacy_behaviour?)"
            ids[0] = src_id
        return enc
    return encode


def encode_sources(tokenizer, src_id: int, texts: list[str]):
    tokenizer.src_lang = ENG
    placeholder = tokenizer.convert_tokens_to_ids(ENG)
    enc = tokenizer(texts, max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt")
    assert (enc["input_ids"][:, 0] == placeholder).all()
    enc["input_ids"][:, 0] = src_id
    return enc


@torch.no_grad()
def translate(model, tokenizer, src_id, texts, beams, bs=16):
    model.eval()
    dev = model.device
    bos = tokenizer.convert_tokens_to_ids(ENG)
    hyps = []
    for i in range(0, len(texts), bs):
        enc = encode_sources(tokenizer, src_id, texts[i:i + bs]).to(dev)
        out = model.generate(**enc, forced_bos_token_id=bos, num_beams=beams,
                             max_length=MAX_LEN + 2)  # +2 = decoder start + eng_Latn
        hyps += [detok(h) for h in tokenizer.batch_decode(out, skip_special_tokens=True)]
    return hyps


def scores(hyps, refs):
    return {"chrf2pp": round(CHRF_METRIC.corpus_score(hyps, [refs]).score, 2),
            "bleu": round(BLEU_METRIC.corpus_score(hyps, [refs]).score, 2)}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="system name, e.g. avg3, random, swh")
    ap.add_argument("--init", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--out_root", default="runs")
    ap.add_argument("--ckpt_dir", default="/content/ckpt" if Path("/content").exists() else "ckpt",
                    help="where training checkpoints go (local disk by default; point at Drive to "
                         "survive Colab disconnects — about 7.5 GB per checkpoint, up to 2 at a time)")
    ap.add_argument("--keep_ckpt", action="store_true",
                    help="keep the checkpoints after the run finishes (default: delete them)")
    ap.add_argument("--save_model", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    splits = Path(args.splits_dir)
    run_dir = Path(args.out_root) / f"{args.name}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # checkpoints (~2.5 GB each, plus optimizer state) stay on local disk; only outputs go to run_dir
    ckpt_dir = Path(args.ckpt_dir) / f"{args.name}_seed{args.seed}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    meta = {"name": args.name, "init": args.init, "seed": args.seed, "model": MODEL_NAME,
            "lr": LR, "warmup": WARMUP_STEPS, "eff_batch": BATCH_SIZE * GRAD_ACCUM,
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "dev_beams": DEV_BEAMS,
            "test_beams": TEST_BEAMS}

    if args.init == "zeroshot":
        src_id = tokenizer.convert_tokens_to_ids("swh_Latn")
    elif args.init.startswith("reuse:"):
        src_id = tokenizer.convert_tokens_to_ids(args.init.split(":", 1)[1])
    else:
        meta.update(add_lmp_token(tokenizer, model, args.init, args.seed))
        src_id = meta["new_token_id"]
    model.to(device)

    train_df, dev_df, test_df = (load_split(splits, s) for s in ("train", "dev", "test"))
    meta["n_train"], meta["n_dev"], meta["n_test"] = len(train_df), len(dev_df), len(test_df)

    if args.init != "zeroshot":
        encode = make_encoder(tokenizer, src_id)
        cols = ["Limbum", "English", "domain"]
        tr = Dataset.from_pandas(train_df).map(encode, batched=True, remove_columns=cols)
        dv = Dataset.from_pandas(dev_df).map(encode, batched=True, remove_columns=cols)

        def compute_metrics(p):
            preds, labels = p
            preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
            h = [detok(x) for x in tokenizer.batch_decode(preds, skip_special_tokens=True)]
            r = [detok(x) for x in tokenizer.batch_decode(labels, skip_special_tokens=True)]
            return {"chrf2pp": CHRF_METRIC.corpus_score(h, [r]).score}

        model.generation_config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(ENG)
        targs = Seq2SeqTrainingArguments(
            output_dir=str(ckpt_dir),
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="chrf2pp", greater_is_better=True,
            per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=8,
            gradient_accumulation_steps=GRAD_ACCUM, gradient_checkpointing=True,
            learning_rate=LR, warmup_steps=WARMUP_STEPS, num_train_epochs=MAX_EPOCHS,
            predict_with_generate=True, generation_max_length=MAX_LEN,
            generation_num_beams=DEV_BEAMS, fp16=(device == "cuda"),
            logging_steps=100, report_to="none", seed=args.seed, data_seed=args.seed,
        )
        trainer = Seq2SeqTrainer(
            model=model, args=targs, train_dataset=tr, eval_dataset=dv,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
            processing_class=tokenizer, compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
        )
        from transformers.trainer_utils import get_last_checkpoint
        last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
        if last:
            print(f"Resuming from {last}")
            meta["resumed_from"] = last
        trainer.train(resume_from_checkpoint=last)
        meta["best_dev_chrf2pp_greedy"] = round(trainer.state.best_metric, 2)
        meta["epochs_run"] = round(trainer.state.epoch, 2)
        meta["log_history"] = trainer.state.log_history
        if args.save_model:
            trainer.save_model(str(run_dir / "best_model"))
        import shutil
        if not args.keep_ckpt:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        model = trainer.model

    # final outputs, beam 4
    for split, df in (("dev", dev_df), ("test", test_df)):
        hyps = translate(model, tokenizer, src_id, df["Limbum"].tolist(), TEST_BEAMS)
        (run_dir / f"{split}_hyp.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        refs = df["English"].tolist()
        meta[f"{split}_all"] = scores(hyps, refs)
        if split == "test":
            for dom in ("nt", "dict"):
                m = (df["domain"] == dom).values
                meta[f"test_{dom}"] = scores([h for h, k in zip(hyps, m) if k],
                                             [r for r, k in zip(refs, m) if k])

    meta["minutes"] = round((time.time() - t0) / 60, 1)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in meta if k.startswith("test") or k == "minutes"}, indent=2))
    print(f"Done → {run_dir}")


if __name__ == "__main__":
    main()