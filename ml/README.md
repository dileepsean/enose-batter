# Model scripts

`run_pipeline.py` trains the classifiers and the shelf-life regression on the simulated CSV and writes `results/`.

```bash
python data/generate_synthetic_dataset.py
python ml/run_pipeline.py
```

Or, from the repository root, `bash scripts/reproduce.sh`.

The coconut-water question is: can the sensor fingerprint tell Fresh, Mild, Moderate and Spoiled apart when the whole batch was held out? Validation is 5-fold `GroupKFold` on `batch_id`. Elapsed time is not a feature. A second forest is given the clock only to show the inflated score; that score is stored as `elapsed_time_leak_random_forest` and is not a result.

Models: majority-class baseline, logistic regression, SVM, Random Forest, XGBoost, a small MLP, and a small 1D-CNN over the 10-number fingerprint. The network is NumPy only (`ml/cnn1d.py`), so the notebook does not need a GPU library.

Figures land in `results/figures/` and are titled as simulated data. `results/METRICS.md` is the table. `dashboard/bundle.js` is what the study dashboard loads.

The notebook `notebooks/enose_spoilage_models.ipynb` calls the same functions.
