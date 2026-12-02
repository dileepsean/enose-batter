# eNose — low-cost monitor for beverage spoilage

An ESP32 and a small gas-sensor board sit at the headspace of a drink and record the gases that appear as it ferments and sours. The aim is to separate freshness classes and to estimate how many hours remain before the drink is spoiled.

The drink in this study is tender coconut water. Sugarcane juice is the second substrate on the collection screens. Idli and dosa batter, and Palmyrah neera, are later work.

**Every model number in this repository was computed on simulated rows.** Real headspace collection is pending. The generator, the figures, the notebook and the study dashboard all say so. Nothing here was trained on laboratory measurements.

Dr. Y. Dileepsean, PhD Processing and Food Engineering, is building this for AI/ML and agri-food roles. The write-up is meant to be readable without a software background. Start with the hardware table, the diagram, and the results section.

## Pages

Once this branch is on `main`, GitHub Pages serves:

- [Home](https://dileepsean.github.io/enose-batter/) — `index.html`
- [Study dashboard](https://dileepsean.github.io/enose-batter/dashboard/) — protocol playback, dataset explorer, model report
- [Collection app](https://dileepsean.github.io/enose-batter/eNose_v4_final.html) — existing guided screens, unchanged
- [Earlier Firebase GUI](https://dileepsean.github.io/enose-batter/eNose_Firebase_GUI.html) — existing screen, unchanged

The two HTML tools already talk to the Firebase project `enose-batter`. If no board is connected, those pages draw a stand-in trace in the browser. Their model percentages are constants in the page source. See [The numbers on the older pages](#the-numbers-on-the-older-pages).

## The problem

Tender coconut water is a fresh, low-acid drink. At a warm room temperature it does not stay that way:

| Time | What changes in the headspace |
| --- | --- |
| About 2–4 h | Ethanol starts to rise |
| About 4–8 h | Other volatile organic compounds rise |
| About 6–10 h | Acetic acid rises |
| About 8 h | The drink is treated as unsafe |
| 4–6 h | Borderline window: ethanol is already up, acetic acid is only starting |

A pH meter, a refractometer and a sensory sheet can label a sample. They do not watch a container continuously, and they need a person at each time point. A cheap sensor board can sit on the headspace and log the same hours. The open question is whether that gas pattern can stand in for the lab sheet, especially in the hours where the classes overlap.

## Hardware

The bench is an ESP32 on an MB-102 breadboard. The operator holds the board at one container's headspace, then carries it to the next container. Readings are taken directly from that headspace.

| Sensor | What it is for | Bus | ESP32 pin |
| --- | --- | --- | --- |
| SGP30 | TVOC and equivalent CO₂ | I2C, address 0x58 | SDA 21, SCL 22 |
| BME688 | Gas resistance, temperature, humidity, pressure | I2C, address **0x76**. The sketch calls `beginReading()` / `endReading()` | SDA 21, SCL 22 |
| MQ-135 | Broad air-quality gases | Analog, ADC1 | GPIO 35 |
| MQ-3 | Alcohol / ethanol | Analog, ADC1 | GPIO 34 |
| MiCS-5524 | CO, alcohol, VOCs | Analog, ADC1 | GPIO 32 |
| DHT12 | Temperature and humidity | Single wire | GPIO 4 |

ADC1 pins are used because ADC2 pins stop responding after Wi-Fi starts.

**Known issues on the present board**

- MiCS-5524 on GPIO 32 reads 0. The firmware still samples the pin and sets `mics_fault`. The simulated column is the response a working sensor would give, and every row says so. A second forest is trained without that channel.
- DHT12 temperature does not match the BME688. Temperature and humidity for the study come from the BME688. `ENABLE_DHT12` can be set to 0 and the part can be removed.

MQ heaters use the 5 V rail. ESP32 pins must stay at or below 3.3 V. Wiring, the BOOT/EN upload sequence, and the serial commands are in [firmware/README.md](firmware/README.md).

The reference sketch tries phone hotspots in a fixed order, waits out a heater warm-up, requires the SGP30 to have run for at least 15 seconds, takes a room-air baseline, and keeps a reading when three samples agree within 3%. It can run **SOLO AUTO** (one container, hourly through hour 12) or **BATCH MANUAL** (three containers, each read when the operator sends `1`, `2` or `3`). Logs go to Firebase, so the existing pages can display them, and to a Google Sheet via the Apps Script in `firmware/apps_script/`. A phone alert is optional through ntfy.sh. Passwords and URLs live in `secrets.h`, which is gitignored. Copy `secrets.h.example`.

## Architecture

```mermaid
flowchart TB
  subgraph bench [Bench]
    cup["Container headspace\n200 mL in a 1.5 L vessel"]
    board["MB-102 board\nSGP30, BME688, MQ-135, MQ-3, MiCS-5524"]
    esp["ESP32 reference sketch"]
    cup --- board --- esp
  end
  phone["Phone hotspot\ntried in priority order"] --- esp
  esp -->|HTTPS JSON| sheet["Google Sheet\nApps Script"]
  esp -->|HTTPS JSON| rtdb["Firebase Realtime Database"]
  esp -->|optional| ntfy["ntfy.sh phone alert"]
  rtdb --> pages["Existing collection pages\nunchanged"]
  sheet --> csv["CSV export, when real runs exist"]
  sim["Simulated CSV\nlabelled synthetic"] --> train["Python training\nGroupKFold by batch"]
  csv --> train
  train --> dash["Study dashboard\nGitHub Pages"]
```

The study dashboard can be opened today. It plays the simulated rows. It will read a real export the same way once that file exists and is labelled as measured data.

## Study protocol

Six steps, in the dashboard and in the way the firmware is driven:

1. **Warm-up.** MQ heaters on, SGP30 running. The sketch will not take a baseline before 3 minutes, and it will not trust SGP30 before 15 seconds.
2. **Baseline.** Room air, no sample. Later gas readings are divided by this baseline. This is a relative calibration, not a certified ppm curve.
3. **Session setup.** Substrate (coconut water or sugarcane juice), batch id, 200 mL in a 1.5 L container, 15 minutes of equilibration, three replicates.
4. **Container reading.** The board is at that container's headspace. One settled reading is stored.
5. **Purge timer.** A wait between readings. The operator leaves the sensors in room air until the timer ends, then carries the board to the next container.
6. **Ground truth.** pH, Brix, and a sensory score from 1 to 9.

Sampling clock for the coconut-water grid: **T0, T2, T4, T6, T8, T24**, three containers each time. The solo firmware mode is a different schedule (every hour for 12 hours) for an unattended run on one container.

### Freshness Index

Scores run from 0 to 100.

```text
pH score      0 at pH 3.6, 100 at pH 5.6
Brix score    0 when Brix has fallen to 55% of the value at filling, 100 at filling
sensory score (sensory − 1) / 8 × 100

FI = 0.40 × pH score + 0.30 × Brix score + 0.30 × sensory score
```

| Class | FI |
| --- | --- |
| Fresh | 75–100 |
| Mild | 50–74 |
| Moderate | 25–49 |
| Spoiled | 0–24 |

On the noise-free reference curve (spoilage rate 1), the index sits at about 94 at filling (Fresh), 87 at 2 h (still Fresh, ethanol just rising), 73 at 4 h (Mild), 60 at 6 h (Mild), 43 at 8 h (Moderate, the unsafe side), and 17 at 24 h (Spoiled). Batches that spoil faster or slower move those crossings. That spread is why a 4 h sample is sometimes still Fresh and sometimes already Mild.

## Simulated data

`data/generate_synthetic_dataset.py` writes 1,152 rows: 40 coconut-water batches and 24 sugarcane-juice batches, 3 replicates, 6 times. Seed 42. Sugarcane juice uses the same chemistry with a higher starting Brix and a faster rate.

Each batch has its own spoilage rate, room temperature and humidity. The three containers share that curve and differ by headspace and sensor noise. Metal-oxide readings follow a voltage-divider shape: more target gas, lower sensor resistance, higher ADC count. A slow drift and a humidity term are included, because those sensors move when the air is wetter. About 4% of rows after T0 are marked as a lid disturbance.

The column dictionary is in [data/README.md](data/README.md).

![Simulated reference gas timeline and Freshness Index](results/figures/kinetics_simulated.png)

![Simulated coconut-water sensor medians](results/figures/sensors_by_hour_simulated.png)

![Simulated class counts by hour](results/figures/class_by_hour_simulated.png)

## Models

The question the numbers answer: **can the sensor fingerprint tell the four Freshness Index classes apart when the model has never seen that batch?**

Features, in fingerprint order: baseline-normalised SGP30 TVOC, SGP30 equivalent CO₂, BME688 gas resistance, MiCS-5524, MQ-135, MQ-3, the MQ-3/MQ-135 ratio, the TVOC/eCO₂ ratio, BME688 temperature, BME688 humidity.

Withheld on purpose: pH, Brix, the sensory score, the index, the class, the clock, and the hidden `sim_*` gas curves. Those curves are how the rows were built. Using them would mark the answer key.

Validation is 5-fold `GroupKFold` on `batch_id`. All three replicates and all six times of a batch stay on the same side of the split. A random row split would let the model train on hour 4 of a batch and be tested on hour 6 of the same batch.

| Model | Role |
| --- | --- |
| Majority class | Baseline. Always guess the largest class |
| Logistic regression | Linear baseline, features standardised |
| SVM (RBF) | Margin classifier, with probability calibration |
| Random Forest | The model the study is built around. 400 trees |
| XGBoost | Boosted trees |
| MLP | Two hidden layers, 32 and 16 units |
| 1D-CNN | Two convolutions over the 10-number fingerprint, then a linear layer. NumPy only |

Shelf life is a separate regression. The target is hours until that batch's noise-free index falls below 25. The mean of the training fold is the baseline. Ridge and a Random Forest regressor are the models. Same features, same batch hold-out.

Train from a checkout:

```bash
pip install -r requirements.txt
python data/generate_synthetic_dataset.py
python ml/run_pipeline.py
```

The notebook [notebooks/enose_spoilage_models.ipynb](notebooks/enose_spoilage_models.ipynb) calls the same code and can be opened in Colab.

## Results on simulated data

Coconut water only. 720 rows, 40 batches. GroupKFold by batch. Sensor fingerprint only.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUC |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 39.7% | 25.0% | 14.2% | 0.500 |
| Logistic regression | 87.6% | 85.8% | 85.0% | 0.981 |
| SVM | 86.9% | 85.6% | 84.5% | 0.966 |
| Random Forest | 89.6% | 87.0% | 86.8% | 0.985 |
| XGBoost | 90.1% | 87.2% | 87.2% | 0.983 |
| MLP | 87.5% | 85.0% | 84.4% | 0.979 |
| 1D-CNN | 86.7% | 84.4% | 83.9% | 0.979 |

XGBoost is slightly ahead on this simulated set. Random Forest is the model the dashboard plays back, because that is the model the study is written around. The two are close. Both are far above the majority baseline.

Random Forest, per class, on the same simulated rows:

| Class | Precision | Recall | F1 | One-vs-rest specificity | Rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | 97.5% | 95.1% | 96.3% | 98.4% | 286 |
| Mild | 89.1% | 90.4% | 89.7% | 95.5% | 208 |
| Moderate | 73.8% | 73.8% | 73.8% | 95.6% | 103 |
| Spoiled | 85.8% | 88.6% | 87.2% | 97.0% | 123 |

The Fresh-class F1 of 96.3% is the score for that one class. It is not an overall accuracy. Moderate is the weak class: the confusion matrix shows the misses sitting on the neighbouring classes, Mild and Spoiled, and never jumping from Fresh to Spoiled.

![Simulated model comparison](results/figures/model_comparison_simulated.png)

![Simulated Random Forest confusion matrix](results/figures/confusion_random_forest_simulated.png)

![Simulated Random Forest ROC](results/figures/roc_random_forest_simulated.png)

Accuracy of the Random Forest by clock time:

| Hour | Accuracy | What that hour is |
| --- | ---: | --- |
| 0 | 100% | Fresh |
| 2 | 100% | Ethanol starting, class still Fresh |
| 4 | 83.3% | Borderline. Fresh and Mild get swapped |
| 6 | 91.7% | Borderline. Mild, with some Moderate |
| 8 | 75.0% | Unsafe point. Hardest single hour |
| 24 | 87.5% | Spoiled, with some Moderate left at the edge |

The 4 h and 6 h rows together are 87.5% (240 rows). Outside that window the figure is 90.6% (480 rows). Hour 8 is harder than the 4–6 h window on this simulator: acetic acid is mid-rise, so Moderate is pulled toward both Mild and Spoiled. That pattern is the research question a real dataset has to answer. These percentages are not that dataset.

![Simulated accuracy by hour](results/figures/accuracy_by_hour_simulated.png)

Two checks that are easy to misread:

- **Without MiCS-5524.** Random Forest accuracy 89.7%, macro F1 87.0%. On this generator the channel is redundant with the others, which is why a dead GPIO 32 does not, by itself, explain a future drop on real data. Real data can still depend on it once the pin is fixed.
- **With the clock included.** Macro F1 rises to 93.0%. The clock and the class move together by construction. That run is stored so the leak is visible. It is not a result.

Permutation importance puts almost all of the drop on `mq3_over_mq135`. Shuffling the other gas columns barely moves the score, because they rise and fall with that ratio. A bar near zero means "the forest did not need this column once the ratio was present." It does not mean the sensor is useless on a real board.

![Simulated permutation importance](results/figures/feature_importance_simulated.png)

Shelf life, same coconut-water rows, same hold-out:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Mean of the training fold | 3.88 h | 4.66 h | ~0 |
| Ridge | 1.75 h | 2.31 h | 0.75 |
| Random Forest | 1.39 h | 2.16 h | 0.78 |

![Simulated shelf-life regression](results/figures/shelf_life_simulated.png)

Sugarcane juice, Random Forest only, same feature rules: accuracy 85.4%, macro F1 84.5%. It is a second substrate, not the headline set.

The one-versus-rest ROC curves sit high (class AUCs about 0.97 to 1.00) while four-class accuracy is 89.6%. That happens because the mistakes are between neighbours. Fresh versus Spoiled is an easy separation on this generator. Mild versus Moderate is not.

## The numbers on the older pages

A resume line of **96.7% accuracy** does not match this repository.

Both collection pages hardcode one display table in JavaScript. The Random Forest entry is:

| | Accuracy | Sensitivity | Specificity | F1 | AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest, as written in the page | 96.2% | 95.8% | **96.7%** | 96.3% | 0.987 |

**96.7% on that page is specificity, not accuracy.** The same table also lists SVM 93.8%, KNN 91.4%, ANN 95.1%, LSTM 97.3% and an ensemble 98.1%. The v4 page highlights the ensemble by AUC. The earlier GUI marks LSTM. None of those figures is produced by training code. The original repository had no dataset, no notebook and no firmware. The pages also simulate live traces when no board is attached.

This revision leaves those pages as they are, so the collection workflow keeps working, and it does not repeat those constants as results. The trained numbers are the simulated table above. Real collection is listed on the roadmap.

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/reproduce.sh
```

That rewrites the CSVs, `results/`, and `dashboard/bundle.js`. Open the dashboard with a local server from the repository root so the pages resolve:

```bash
python3 -m http.server 8000
```

Then open `http://127.0.0.1:8000/` and `http://127.0.0.1:8000/dashboard/`.

## Security

The Firebase web key is already in the two collection pages. [SECURITY.md](SECURITY.md) is the click-by-click list: HTTP referrer restriction, Realtime Database rules that keep those pages working, and what has to stay in `secrets.h`.

## Roadmap

1. Collect the coconut-water grid for real: T0, T2, T4, T6, T8, T24, three containers, pH, Brix, sensory 1–9. Replace the simulated training file only when that export exists, and label it as measured.
2. Repair MiCS-5524 on GPIO 32, or drop the channel from the feature list until it reads something other than zero.
3. Decide whether the DHT12 stays. The BME688 already covers temperature and humidity.
4. Re-fit the same GroupKFold comparison on the measured rows before quoting any accuracy outside this repository.
5. Idli and dosa batter fermentation, as its own protocol. The collection screens were drafted around that student practical. It is not part of the beverage model above.
6. Palmyrah neera, after coconut water and sugarcane juice have measured sets.
7. Sign-in on the Firebase writes, after the collection pages can sign in. Doing it earlier would stop those pages from saving.

## Repository map

| Path | What it is |
| --- | --- |
| `index.html` | GitHub Pages home |
| `dashboard/` | Study dashboard. `bundle.js` is the simulated report it loads |
| `eNose_v4_final.html`, `eNose_Firebase_GUI.html` | Existing collection screens, unchanged |
| `firmware/` | ESP32 reference sketch, secrets example, Apps Script |
| `data/` | Generator and simulated CSVs |
| `ml/` | Training script, feature list, 1D-CNN |
| `notebooks/enose_spoilage_models.ipynb` | Same training, with the reasoning written out |
| `results/` | Metrics, out-of-fold predictions, figures |
| `SECURITY.md` | Firebase console steps |

## Author

**Dr. Y. Dileepsean**, PhD Processing and Food Engineering. Teaching Associate, Department of Food Process Engineering, Dr. NTR College of Food Science and Technology, Bapatla, Acharya N.G. Ranga Agricultural University.

The collection screens name the undergraduate team working with him on the batter practical: Keerthika Paramesh Thera, Debora Mutyala, Padmini Sai Nakkina, Kavyasri Teella and Prem Chandu Pamula. This repository keeps those screens and treats batter fermentation as follow-on work.

## License

[MIT](LICENSE). Copyright 2026 Dr. Y. Dileepsean.
