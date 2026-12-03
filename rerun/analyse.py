"""
analyse.py
==========
Collects every run in <runs_dir>/<name>_seed<k>/ and writes:
  results_per_seed.csv   chrF2++ / BLEU per system and seed (all, NT, dict)
  results_summary.csv    mean ± sd over seeds, and paired bootstrap vs the reference system

Paired bootstrap: 1,000 resamples of test sentences; in each resample the corpus chrF2++ is
averaged over a system's seeds, and p is the share of resamples where the system does not beat
the reference (one-sided). Run on CPU, no GPU needed.

    python rerun/analyse.py --runs_dir runs --splits_dir data/splits --ref avg3
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

CHRF_METRIC = CHRF(word_order=2, beta=2)


def chrf_from_stats(stats: np.ndarray) -> float:
    """Corpus chrF from summed sentence statistics (same as sacrebleu corpus_score)."""
    return CHRF_METRIC._compute_f_score(list(stats.sum(axis=0)))


def sent_stats(hyps, refs) -> np.ndarray:
    return np.array([CHRF_METRIC._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(hyps, refs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--ref", default="avg3")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    refs = pd.read_csv(Path(args.splits_dir) / "test.csv")["English"].tolist()
    rows, stats = [], {}
    for d in sorted(Path(args.runs_dir).glob("*_seed*")):
        meta_p, hyp_p = d / "meta.json", d / "test_hyp.txt"
        if not (meta_p.exists() and hyp_p.exists()):
            continue
        meta = json.loads(meta_p.read_text())
        hyps = hyp_p.read_text(encoding="utf-8").rstrip("\n").split("\n")
        assert len(hyps) == len(refs), f"{d}: {len(hyps)} lines, expected {len(refs)}"
        rows.append({"system": meta["name"], "init": meta["init"], "seed": meta["seed"],
                     "chrf2pp": meta["test_all"]["chrf2pp"], "bleu": meta["test_all"]["bleu"],
                     "chrf2pp_nt": meta["test_nt"]["chrf2pp"], "chrf2pp_dict": meta["test_dict"]["chrf2pp"],
                     "epochs": meta.get("epochs_run"), "minutes": meta.get("minutes")})
        stats.setdefault(meta["name"], []).append(sent_stats(hyps, refs))

    per_seed = pd.DataFrame(rows).sort_values(["system", "seed"])
    per_seed.to_csv("results_per_seed.csv", index=False)

    rng = np.random.default_rng(0)
    n = len(refs)
    idx = rng.integers(0, n, size=(args.n_boot, n))

    def boot(name):
        return np.array([np.mean([chrf_from_stats(s[i]) for s in stats[name]]) for i in idx])

    ref_boot = boot(args.ref) if args.ref in stats else None
    summ = []
    for name, g in per_seed.groupby("system"):
        r = {"system": name, "init": g["init"].iloc[0], "n_seeds": len(g)}
        for c in ("chrf2pp", "bleu", "chrf2pp_nt", "chrf2pp_dict"):
            r[c] = round(g[c].mean(), 2)
            r[c + "_sd"] = round(g[c].std(ddof=1), 2) if len(g) > 1 else None
        if ref_boot is not None and name != args.ref:
            b = boot(name)
            diff = b - ref_boot
            r[f"delta_vs_{args.ref}"] = round(float(diff.mean()), 2)
            r["ci95"] = [round(float(np.percentile(diff, 2.5)), 2), round(float(np.percentile(diff, 97.5)), 2)]
            r["p_not_better"] = round(float((diff <= 0).mean()), 3)
            r["p_not_worse"] = round(float((diff >= 0).mean()), 3)
        summ.append(r)
    summary = pd.DataFrame(summ).sort_values("chrf2pp", ascending=False)
    summary.to_csv("results_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
