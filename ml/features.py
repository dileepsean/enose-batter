"""
Columns the models are allowed to see.

The freshness class is computed from pH, Brix and the sensory score.
Those three are the ground truth, so they stay out of the feature matrix.
Elapsed time also stays out of the primary model: on this simulator the
clock and the class move together, and using the clock inflates the score.
The hidden simulator drivers (sim_*) stay out as well.

Temperature and humidity from the BME688 stay in. They are environment
readings a real device would have, and metal-oxide sensors drift with them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "combined_synthetic.csv"

# Order is the "fingerprint" the 1D-CNN reads from left to right.
FEATURE_COLUMNS = [
    "sgp30_tvoc_norm",
    "sgp30_eco2_norm",
    "bme688_gas_norm",
    "mics5524_norm",
    "mq135_norm",
    "mq3_norm",
    "mq3_over_mq135",
    "tvoc_over_eco2",
    "bme688_temp_c",
    "bme688_rh_pct",
]

MICS_COLUMNS = ["mics5524_norm"]

FEATURE_NOTES = {
    "sgp30_tvoc_norm": "SGP30 total VOC, divided by the room-air baseline.",
    "sgp30_eco2_norm": "SGP30 equivalent CO2, divided by the room-air baseline. This is not an NDIR CO2 reading.",
    "bme688_gas_norm": "BME688 gas resistance divided by its room-air baseline. Falls as the headspace gets heavier.",
    "mics5524_norm": "MiCS-5524 ADC divided by baseline. Modelled as a working sensor. The current breadboard reads 0.",
    "mq135_norm": "MQ-135 air-quality ADC divided by baseline. Responds to a broad mix of spoilage gases.",
    "mq3_norm": "MQ-3 alcohol ADC divided by baseline. Rises mainly with ethanol.",
    "mq3_over_mq135": "Alcohol channel divided by the broad air-quality channel. High while ethanol leads the other gases.",
    "tvoc_over_eco2": "TVOC divided by equivalent CO2. A second view of the same SGP30 pair.",
    "bme688_temp_c": "Headspace temperature from the BME688, in degrees Celsius.",
    "bme688_rh_pct": "Headspace relative humidity from the BME688.",
}

# Anything in this set would leak the label or the simulator's answer key.
FORBIDDEN_COLUMNS = {
    "ph",
    "brix",
    "brix_initial",
    "sensory_1to9",
    "ph_score",
    "brix_score",
    "sensory_score",
    "freshness_index",
    "freshness_class",
    "hours_to_spoilage",
    "time_h",
    "time_window",
    "is_borderline_window",
    "sim_ethanol",
    "sim_voc",
    "sim_acetic",
    "sim_spoil_rate",
    "sim_disturbance",
    "data_source",
    "substrate",
}

CLASSES = ["Fresh", "Mild", "Moderate", "Spoiled"]


def load_dataset(path=None) -> pd.DataFrame:
    csv_path = Path(path) if path else DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run: python data/generate_synthetic_dataset.py"
        )
    frame = pd.read_csv(csv_path)
    if not (frame["data_source"] == "synthetic").all():
        raise ValueError("Dataset contains a row that is not marked synthetic.")
    return frame


def feature_matrix(frame: pd.DataFrame, columns=None):
    columns = list(columns or FEATURE_COLUMNS)
    overlap = set(columns) & FORBIDDEN_COLUMNS
    if overlap:
        raise ValueError(f"Refusing leaked columns: {sorted(overlap)}")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return frame[columns].to_numpy(dtype=float), columns


def class_index(frame: pd.DataFrame):
    unknown = set(frame["freshness_class"].unique()) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unknown classes: {unknown}")
    lookup = {name: index for index, name in enumerate(CLASSES)}
    return frame["freshness_class"].map(lookup).to_numpy(dtype=int)
