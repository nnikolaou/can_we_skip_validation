# GenMeasures-Bench: datasheet

Per-model records for evaluating **training-data-only generalization measures as substitutes for validation in model
selection**. Accompanies the article "Can we skip validation? A cross-family, cost-aware study of generalization measures for model selection" (N. Nikolaou).
Structured following *Datasheets for Datasets* (Gebru et al., 2021). Machine-readable metadata: `croissant.json`
(Croissant 1.0). Leaderboard: `leaderboard.md` (regenerate with `python benchmark/leaderboard.py`).

## Files
| File | Rows | One row per | Key columns |
| --- | --- | --- | --- |
| `genmeasures_bench.csv.gz` | see `leaderboard.md` header / `build_benchmark.py` output | trained classifier | `collection, dataset, family, config_id, seed, config, test_err, test_err_shift, test_nll, train_err, gen_gap`, every measure, its cost `t_<measure>` (s), probabilistic targets `test_auc, test_brier, cv_auc, cv_brier, cv_nll` |
| `genmeasures_bench_regression.csv.gz` | | trained regressor | same layout; `test_err` = test MSE on standardised targets |
| `genmeasures_bench_fidelity.csv.gz` | | classifier, fidelity run | timed learning curve on a fixed 80/20 split: `lc_err_<f>, lc_n_<f>, lc_t_<f>` for training fractions 1/16..1 |
| `genmeasures_bench_zoo.csv.gz` | | (target task, pretrained extractor) | probe `test_err`, LogME/LEEP/NCE/H-score, probe fit statistics, closed-form LOO, CV, hold-out, costs |

Collections in the main table: `original` (16 synthetic + 9 real datasets), `pmlb` (24 PMLB datasets),
`original_seed1/2` (extra seeds), `intervention_label_noise`, `intervention_fixed_loss`, `large_40cand` (6 PMLB datasets,
up to 40 candidates), `extrapolation_shift` (12 PMLB datasets split along the first principal component; `test_err_shift`
is the extrapolation error), `cnn_tasks` (7 image tasks, 30 CNNs each), `pmlb_resplit` (two further train/test
partitions of the PMLB datasets, same configurations), `external_preregistered` (18 unseen PMLB datasets of the
pre-registered external validation), `cnn_tasks_fixed_loss` (CNN configurations retrained to a fixed training loss).

**Orientation.** Every measure column is oriented so that a LOWER value predicts a BETTER model (e.g. `neg_margin_mean`,
`neg_logml`). Column names are documented in the paper (main Table 1 and the measure catalogue of the Supplementary Material) and in `gm/*.py`.

## Motivation
Generalization measures are usually evaluated within one model class and by correlation with the generalization gap.
The benchmark supports evaluating them by the model they would *select*, across classical, ensemble and neural
families, against cross-validation and cheap resampling baselines, with measured compute.

## Composition
Each record is one fitted model: configuration, test error(s), training statistics and every measure. Instances are
grouped into *tasks* (collection x dataset x family x seed); a measure is scored by within-task Spearman correlation
with test error and by selection regret. No personal or sensitive data: all datasets are public benchmark data
(scikit-learn, UCI-derived, Fashion-MNIST, PMLB) or synthetic.

## Collection process
All models were trained on CPUs by the code in `gm/` (`gm.run`, `gm.regression`, `gm.zoo`), with configurations sampled
by a seeded procedure (re-trainable exactly with `--replay`). Test sets are disjoint from training data; resampling
estimates use the training data only.

## Preprocessing
Features standardised on training data; classes with < 20 examples dropped (PMLB); images 2x2 average-pooled to 14x14.

## Uses
Scoring a new measure: `python benchmark/score.py --scores my_scores.csv` (columns `dataset,family,config_id,seed,score`;
lower = better). Not suitable for claims about large-scale deep networks (CPU-scale models only).

## Distribution and maintenance
Released under CC BY 4.0 (data; https://creativecommons.org/licenses/by/4.0/) on Zenodo, https://doi.org/10.5281/zenodo.24476828, together with the code
(MIT licence; https://github.com/nnikolaou/can_we_skip_validation, https://doi.org/10.5281/zenodo.24477177). Versioned with the article; corrections and new leaderboard
entries via the repository issue tracker and pull requests.
