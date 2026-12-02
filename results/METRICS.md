# Metrics on simulated data

These figures were computed from `data/combined_synthetic.csv`.
They are not laboratory results. Real collection is pending.

Scope: tender-coconut rows only. Features are the sensor fingerprint
(baseline-normalised gas channels, two ratios, BME688 temperature and humidity).
Labels are the four Freshness Index classes. Validation is 5-fold GroupKFold
by `batch_id`.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUC |
| --- | ---: | ---: | ---: | ---: |
| majority baseline | 39.7% | 25.0% | 14.2% | 0.500 |
| logistic regression | 87.6% | 85.8% | 85.0% | 0.981 |
| svm | 86.9% | 85.6% | 84.5% | 0.966 |
| random forest | 89.6% | 87.0% | 86.8% | 0.985 |
| xgboost | 90.1% | 87.2% | 87.2% | 0.983 |
| mlp | 87.5% | 85.0% | 84.4% | 0.979 |
| cnn1d | 86.7% | 84.4% | 83.9% | 0.979 |

Random Forest accuracy inside the 4–6 h window: 87.5% (240 rows).
Random Forest accuracy outside that window: 90.6% (480 rows).

Random Forest without the MICS-5524 feature: accuracy 89.7%, macro F1 87.0%.
The bench unit currently reads 0 on that pin, so this row is the relevant sensitivity check.

Random Forest given elapsed hours as well (inflated, not a result): macro F1 93.0%.

Shelf-life Random Forest: MAE 1.39 h, RMSE 2.16 h, R² 0.783.
Mean-hours baseline MAE: 3.88 h.
