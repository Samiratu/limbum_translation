"""
evaluation.py
=============
Evaluation metrics for Limbum–English MT (paper §6.2).

Metrics
-------
  chrF2++        — primary (CHRF word_order=2, beta=2)
  SacreBLEU      — secondary (signature: nrefs:1|case:lc|eff:no|tok:13a|smooth:exp)
  Diacritic Acc  — targeted tonal-fidelity metric (paper §6.2, DA)

All metrics support bootstrap confidence intervals (1,000 iterations).

Usage
-----
    from src.evaluation import evaluate_all, print_results_table
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Callable

import numpy as np
from sacrebleu.metrics import BLEU, CHRF


def clean_text(text: str) -> str:
    """Remove sentencepiece/BPE tokenization artifacts (spaces before punctuation)."""
    # collapse multiple spaces
    text = re.sub(r' +', ' ', text)
    # remove space before punctuation: " ." → "."  etc.
    text = re.sub(r' ([.,!?;:\)\]\}%])', r'\1', text)
    # remove space after open bracket/quote
    text = re.sub(r'([\(\[\{]) ', r'\1', text)
    return text.strip()


# ── Core metrics ───────────────────────────────────────────────────────────────

def compute_chrf2pp(hypotheses: list[str], references: list[str]) -> float:
    """chrF2++: character n-gram F-score, word_order=2, beta=2 (recall-weighted)."""
    metric = CHRF(word_order=2, beta=2)
    return metric.corpus_score(hypotheses, [references]).score


def compute_sacrebleu(hypotheses: list[str], references: list[str]) -> float:
    """SacreBLEU with paper's reported signature."""
    metric = BLEU(tokenize="13a", lowercase=True, smooth_method="exp")
    return metric.corpus_score(hypotheses, [references]).score


def _has_diacritic(token: str) -> bool:
    """True if token contains at least one Unicode combining mark (Mn/Mc/Me)."""
    for ch in unicodedata.normalize("NFD", token):
        if unicodedata.category(ch).startswith("M"):
            return True
    return False


def compute_diacritic_accuracy(
    hypotheses: list[str], references: list[str]
) -> tuple[float, int, int]:
    """
    Diacritic Accuracy (DA).

    For every token in a reference sentence that carries at least one Unicode
    combining diacritic, check whether the hypothesis token at the same position
    is an exact NFC match (including all diacritics).

    Returns
    -------
    (score_pct, n_correct, n_total_diacritic_tokens)
    """
    n_correct = n_total = 0
    for hyp_sent, ref_sent in zip(hypotheses, references):
        hyp_toks = hyp_sent.strip().split()
        ref_toks = ref_sent.strip().split()
        for i, ref_tok in enumerate(ref_toks):
            ref_nfc = unicodedata.normalize("NFC", ref_tok)
            if not _has_diacritic(ref_nfc):
                continue
            n_total += 1
            if i < len(hyp_toks):
                hyp_nfc = unicodedata.normalize("NFC", hyp_toks[i])
                if hyp_nfc == ref_nfc:
                    n_correct += 1
    da = (n_correct / n_total * 100.0) if n_total > 0 else None
    return da, n_correct, n_total


# ── Bootstrap CI ──────────────────────────────────────────────────────────────

def bootstrap_ci(
    hypotheses:  list[str],
    references:  list[str],
    metric_fn:   Callable[[list[str], list[str]], float],
    n_bootstrap: int   = 1_000,
    ci:          float = 0.95,
    seed:        int   = 42,
) -> tuple[float, float, float]:
    """
    Parametric bootstrap confidence interval.

    Returns
    -------
    (point_estimate, lower_bound, upper_bound)
    """
    rng  = np.random.default_rng(seed)
    n    = len(hypotheses)
    boot_scores: list[float] = []

    for _ in range(n_bootstrap):
        idx      = rng.integers(0, n, size=n).tolist()   # convert numpy.int64 → Python int
        boot_h   = [hypotheses[i] for i in idx]
        boot_r   = [references[i]  for i in idx]
        try:
            s = metric_fn(boot_h, boot_r)
            boot_scores.append(s if not isinstance(s, tuple) else s[0])
        except Exception:
            continue

    # Drop None values that can arise from bootstrap samples with no diacritic tokens
    boot_scores = [s for s in boot_scores if s is not None]
    if len(boot_scores) == 0:
        base = metric_fn(hypotheses, references)
        if isinstance(base, tuple):
            base = base[0]
        return float(base) if base is not None else 0.0, 0.0, 0.0
    arr   = np.array(boot_scores, dtype=float)
    alpha = (1 - ci) / 2
    lo    = float(np.percentile(arr, alpha * 100))
    hi    = float(np.percentile(arr, (1 - alpha) * 100))
    base  = metric_fn(hypotheses, references)
    if isinstance(base, tuple):
        base = base[0]
    return float(base), lo, hi


# ── Composite evaluator ───────────────────────────────────────────────────────

def evaluate_all(
    hypotheses:  list[str],
    references:  list[str],
    system_name: str  = "",
    bootstrap:   bool = True,
    n_bootstrap: int  = 1_000,
) -> dict:
    """
    Run all three metrics and return a results dict.

    Keys: system, n_pairs, chrf2pp, sacrebleu, diacritic_accuracy,
          da_correct, da_total, [chrf2pp_ci95, da_ci95 if bootstrap=True]
    """
    hypotheses = [clean_text(h) for h in hypotheses]
    references  = [clean_text(r) for r in references]

    chrf   = compute_chrf2pp(hypotheses, references)
    bleu   = compute_sacrebleu(hypotheses, references)
    da, da_correct, da_total = compute_diacritic_accuracy(hypotheses, references)

    results: dict = {
        "system":             system_name,
        "n_pairs":            len(hypotheses),
        "chrf2pp":            round(chrf, 2),
        "sacrebleu":          round(bleu, 2),
        "diacritic_accuracy": round(da, 2) if da is not None else None,
        "da_correct":         da_correct,
        "da_total":           da_total,
    }

    if bootstrap:
        _, chrf_lo, chrf_hi = bootstrap_ci(hypotheses, references, compute_chrf2pp, n_bootstrap)
        results["chrf2pp_ci95"] = (round(chrf_lo, 2), round(chrf_hi, 2))
        if da_total > 0:
            def _da_metric(h, r):
                val = compute_diacritic_accuracy(h, r)[0]
                return val if val is not None else 0.0
            _, da_lo, da_hi = bootstrap_ci(
                hypotheses, references,
                _da_metric,
                n_bootstrap,
            )
            results["da_ci95"] = (round(da_lo, 2), round(da_hi, 2))
        else:
            results["da_ci95"] = None

    return results


# ── Pretty-printing ───────────────────────────────────────────────────────────

def print_results_table(results_list: list[dict]) -> None:
    """Print a Markdown table to stdout."""
    header = ("| {:<35} | {:>7} | {:>7} | {:>7} | {:>7} |"
              .format("System", "chrF2++", "DA (%)", "BLEU", "n_pairs"))
    sep    = "|" + "-"*37 + "|" + "-"*9 + "|" + "-"*9 + "|" + "-"*9 + "|" + "-"*9 + "|"
    print(header)
    print(sep)
    for r in results_list:
        ci_chrf = (f" [{r['chrf2pp_ci95'][0]:.1f}–{r['chrf2pp_ci95'][1]:.1f}]"
                   if "chrf2pp_ci95" in r else "")
        ci_da  = (f" [{r['da_ci95'][0]:.1f}\u2013{r['da_ci95'][1]:.1f}]"
                   if r.get("da_ci95") else "")
        da_val = r.get("diacritic_accuracy")
        da_str = f"{da_val:>5.2f}" if da_val is not None else "  N/A"
        print(
            f"| {r['system']:<35} | {r['chrf2pp']:>5.2f}{ci_chrf:>0} "
            f"| {da_str}{ci_da:>0} "
            f"| {r['sacrebleu']:>6.2f} | {r['n_pairs']:>7} |"
        )


def save_results(results_list: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=2)
    print(f"Results saved → {out_path}")
