# Simulated datasets

These CSV files were produced by `generate_synthetic_dataset.py`. Every row has `data_source` set to `synthetic`. They are not laboratory measurements. Real collection is pending.

| File | What it is |
| --- | --- |
| `coconut_water_synthetic.csv` | 40 batches × 3 containers × 6 times. This is the set the model report uses. |
| `sugarcane_juice_synthetic.csv` | 24 batches, same design, faster spoilage and a higher starting Brix. |
| `combined_synthetic.csv` | Both substrates. |
| `reference_kinetics_synthetic.csv` | Noise-free tender-coconut curve, spoil rate 1, for the timeline figure. |
| `dataset_card.json` | Seed, formula, class bins, and row counts. |

Regenerate with:

```bash
python data/generate_synthetic_dataset.py
```

The seed is 42.

## Protocol stored on every row

- 200 mL in a 1.5 L container
- 15 min equilibration, then one settled reading
- Times 0, 2, 4, 6, 8 and 24 hours
- Three replicates that share a batch curve and differ by sensor noise

## Freshness Index

```text
pH score      0 at pH 3.6, 100 at pH 5.6
Brix score    0 when Brix has fallen to 55% of the fill value, 100 at the fill value
sensory score (sensory − 1) / 8 × 100, sensory on a 1–9 sheet

FI = 0.40 × pH score + 0.30 × Brix score + 0.30 × sensory score
```

| Class | FI |
| --- | --- |
| Fresh | 75–100 |
| Mild | 50–74 |
| Moderate | 25–49 |
| Spoiled | 0–24 |

`hours_to_spoilage` is the hours from that row until FI would fall below 25 on the batch's noise-free curve.

`is_borderline_window` is 1 at 4 h and 6 h. That is the ethanol-up, acetic-acid-just-starting window.

## Columns the models are allowed to see

Baseline-normalised SGP30 TVOC, SGP30 equivalent CO₂, BME688 gas resistance, MiCS-5524, MQ-135, MQ-3, the MQ-3/MQ-135 ratio, the TVOC/eCO₂ ratio, and BME688 temperature and humidity.

pH, Brix, sensory scores, FI, the class, the clock, and every `sim_*` column are withheld. `sim_ethanol`, `sim_voc` and `sim_acetic` are the hidden drivers used to build the rows. They are the answer key, not measurements.

## MiCS-5524

`mics5524_adc` in these files is the response a working sensor would give. The ESP32 on the bench currently reads 0 on GPIO 32. The status column says that on every row. The model report includes a forest trained without this channel.
