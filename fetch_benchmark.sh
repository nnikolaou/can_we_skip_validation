#!/usr/bin/env bash
# Download the full per-model results and analysis outputs (GenMeasures-Bench, Zenodo) into the repository root,
# so that every analysis script, table and figure can be regenerated.
# Dataset DOI: https://doi.org/ZENODO_DATA_DOI
set -euo pipefail
cd "$(dirname "$0")"
URL="https://zenodo.org/records/ZENODO_DATA_RECORD_ID/files/genmeasures-bench-full-v1.0.0.zip?download=1"
curl -L -o genmeasures-bench-full.zip "$URL"
unzip -q -o genmeasures-bench-full.zip
# the archive contains one top-level folder; move its contents into the repository root
if [ -d genmeasures-bench ]; then cp -r genmeasures-bench/. . && rm -rf genmeasures-bench; fi
rm genmeasures-bench-full.zip
echo "Done: results_*/, analysis/, analysis_5seed/ and sandbox/ are in place."
