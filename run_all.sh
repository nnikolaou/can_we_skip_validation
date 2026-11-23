#!/bin/bash
# Full reproduction: data -> experiments -> analyses -> paper.  ~2.5 CPU-hours on 2 cores.
set -e
./fetch_data.sh
# Re-run the exact shipped configurations into results_rerun/ (drop --replay to sample fresh ones).
# To analyse the re-run, point analyses at it by renaming results_rerun/ to results/.
python -m gm.run --shard 0/2 --out results_rerun --replay results & python -m gm.run --shard 1/2 --out results_rerun --replay results & wait
python -m gm.meta
python -m gm.analyze && python -m gm.analyze_extra && python -m gm.nn_interpolating
for p in mlp svm krr logreg knn tree rf gbm shared cross; do python -m gm.metamodel $p; done
python -c "import pandas as pd, glob; pd.concat([pd.read_csv(f) for f in glob.glob('analysis/meta_parts/*.csv')]).to_csv('analysis/metamodel_lodo.csv', index=False)"
python -m gm.metamodel_analysis && python -m gm.metamodel_conditions && python -m gm.metamodel_interpret
python -m gm.decomposition && python -m gm.v2_analysis && python benchmark/build_benchmark.py   # requires the runv2.sh results
python -m gm.fidelity_analysis && python -m gm.theory && python -m gm.simple_rule && SMALL_TREE=1 python -m gm.simple_rule   # requires runv3.sh results
python -m gm.large_analysis && python -m gm.v3_analysis
python -m gm.shap_analysis && python -m gm.partial_check && python -m gm.v4_probe_analysis   # requires runv4.sh results
python -m gm.zoo && python -m gm.detector_free && python -m gm.stats_v5 && python -m gm.v5_cnn && python -m gm.hpo_analysis   # requires runv5c.sh results
python -m gm.prereg evaluate && python -m gm.theory_rank && python -m gm.search_measures && python -m gm.v5_cnn   # requires runv6.sh results
python benchmark/build_benchmark.py && python benchmark/leaderboard.py
python paper/make_figures.py && python paper/make_tables.py
cd paper && latexmk -pdf main.tex
bash runv8.sh && python -m gm.v8_analysis && python -m gm.v8_tuning_compare   # v8: no-refit deployment and tuned measure hyperparameters
bash runv9.sh 0 1 && python -m gm.v9_analysis   # v9: gated experts, learning to rank, measure-guided hold-out
python -m gm.vscv_analysis   # Table: when a measure rivals CV
bash runseeds.sh 0 1 && python -m gm.seeds_analysis   # five training seeds
bash runpoison.sh 0 1 & bash runpoison.sh 1 2; wait; python -m gm.poison_analysis   # v12: poisoned training data
python -m gm.v10_analysis   # v12: capacity-path, abstain-or-validate, robust/similarity and spectral combinations
python -m gm.stack_analysis   # v13: stacking / tie-breaking measures with CV and hold-out, incl. poisoned data
