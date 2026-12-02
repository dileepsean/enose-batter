#!/usr/bin/env bash
# Rebuild the simulated CSVs, the model report, and the dashboard bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 data/generate_synthetic_dataset.py
python3 ml/run_pipeline.py
echo "Simulated dataset and model report refreshed."
