# Limbum init re-run (AfricaNLP 2027)

Re-runs the Limbum→English embedding-initialization experiments on corrected data, with the same
schedule for every system and 3 seeds.

## What changed from the arXiv version

| | arXiv (2608.07629) | Re-run |
|---|---|---|
| Limbum NT text | legacy 8-bit font encoding (á, ú, ñ standing in for ɛ, ʉ, ŋ; tone typed as è/ê after the vowel) | Unicode (verified conversion from the tone paper) |
| Split | random 80/10/10 (test verses next to training verses) | NT in 20 contiguous blocks (16/2/2); dictionary random 80/10/10 |
| Pairs | 8,837 (reported) | 8,829: train 7,062 / dev 884 / test 883 |
| New token | S2a reused `swh_Latn`; S2b added `lmp_Latn` | every system adds `lmp_Latn`; only its initial vector differs |
| Freeze phase | described in the paper, **not in the released code** | none (matches what was actually run) |
| Seeds | one (42) | 1, 2, 3 |
| Dev selection | beam 4 every epoch, patience 3 (can only stop a 5-epoch run at epoch 4) | greedy every epoch, patience 2; beam 4 for final outputs |

## Files

- `data/unicode_block_split.csv`: corrected corpus with the split
- `prepare_data.py`: writes `data/splits/*.csv` in the format the existing repo uses (so `src/train_transformer.py` still works for S1)
- `train_init.py`: one run = one system × one seed
- `analyse.py`: tables + paired bootstrap against `avg3` (CPU)
- `run_sheet.csv`: the 37 runs. Put your name in `owner` before starting, mark `status` when done

## Running on Colab (T4, about 1 h 45 min per run)

The files live in `rerun/` inside the limbum_translation repo; run everything from the repo root.

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/Samiratu/limbum_translation /content/limbum_translation
%cd /content/limbum_translation
!pip -q install sacrebleu
!python rerun/prepare_data.py --repo_root .
!python rerun/train_init.py --name avg3 --init avg:swh_Latn,lug_Latn,lin_Latn --seed 1 \
    --out_root /content/drive/MyDrive/limbum_rerun/runs
```

Each run writes `runs/<name>_seed<k>/` with `test_hyp.txt`, `dev_hyp.txt` and `meta.json`
(scores, epochs, minutes, and the 5 language tokens nearest to the initial `lmp_Latn` vector).
Training checkpoints are saved once per epoch. By default they go to the local Colab disk
(`/content/ckpt`) and are deleted at the end. To keep them on Drive, add
`--ckpt_dir /content/drive/MyDrive/limbum_rerun/ckpt`: a run that disconnects then resumes from its
last saved epoch when you rerun the same command. Each checkpoint is about 7.5 GB (model + optimizer)
and up to two exist during a run, so the Drive needs ~15 GB free per run in progress.
Add `--keep_ckpt` to keep them after the run, or `--save_model` to keep only the final model (~2.5 GB).

**Shared folder:** the owner creates `limbum_rerun/runs` in their Drive and shares it (Editor) with
everyone. Each person opens the shared folder in Drive and uses *Organize → Add shortcut → My Drive*,
so `/content/drive/MyDrive/limbum_rerun/runs` is the same folder for all of us.

## Order

1. **Sanity run first** (`avg3`, seed 1): check it finishes, the time per run, and that test chrF2++ is in a plausible range.
2. **Priority 1** (rows 1–21 + S0): avg3, random, swh, lug, lin, kin, fra × 3 seeds. Seed 1 of everything comes before seed 2.
3. **Priority 2** (rows 22–36): zul, yor, eng, avg5, reuse_swh × 3 seeds, if time allows.
4. **S1** (Transformer from scratch): `python rerun/prepare_data.py --repo_root . --bpe`, then the existing `src/train_transformer.py`.

Then `python rerun/analyse.py --runs_dir /content/drive/MyDrive/limbum_rerun/runs --ref avg3`.