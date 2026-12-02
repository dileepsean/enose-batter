#!/usr/bin/env python3
"""
Simulated headspace dataset for the eNose beverage-spoilage study.

Every row this file writes is synthetic. It is a teaching and software
stand-in for laboratory measurements that have not been collected yet.
Nothing here was measured on a real coconut, a real sensor board, or a
real batch of sugarcane juice.

What the curves follow
----------------------
Tender-coconut spoilage at warm room temperature, as used by this project:

  * ethanol rises over about 2–4 h
  * other volatile organic compounds rise over about 4–8 h
  * acetic acid rises over about 6–10 h
  * the drink is treated as unsafe from about 8 h
  * 4–6 h is the borderline window the study cares about

The sampling plan matches the written protocol:

  * 200 mL in a 1.5 L container
  * one settled reading after 15 min of equilibration
  * 3 replicate containers
  * clock times T0, T2, T4, T6, T8 and T24 hours

Sugarcane juice uses the same chemistry with a higher starting Brix and a
faster rate, because the collection app's second substrate is sugarcane juice.

Idli/dosa batter and Palmyrah neera are roadmap substrates. This generator
does not write rows for them.

Freshness Index (the label)
---------------------------
Scores are on a 0–100 scale:

  pH score      0 at pH 3.6, 100 at pH 5.6
  Brix score    0 when Brix has fallen to 55% of the fill value, 100 at fill
  sensory score (sensory − 1) / 8 × 100, sensory on the 1–9 sheet

  FI = 0.40 × pH score + 0.30 × Brix score + 0.30 × sensory score

  Fresh     75–100
  Mild      50–74
  Moderate  25–49
  Spoiled    0–24

The MICS-5524 column is the response a working sensor would give. On the
present ESP32 breadboard that channel reads 0 (GPIO32). See the README.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
VERSION = "synthetic-v1"
PROTOCOL_HOURS = (0, 2, 4, 6, 8, 24)
SAMPLE_VOLUME_ML = 200
CONTAINER_VOLUME_ML = 1500
EQUILIBRATION_MIN = 15

# Anchors for the three ground-truth scores. These are a transparent lab
# scale for the simulator, written so a reader can recompute FI from the CSV.
PH_SCORE_LOW = 3.6
PH_SCORE_HIGH = 5.6
BRIX_RETENTION_FLOOR = 0.55

N_COCONUT_BATCHES = 40
N_SUGARCANE_BATCHES = 24
REPLICATES = 3

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def sigmoid(t, midpoint, steepness):
    """Logistic curve. At t = midpoint the value is 0.5."""
    z = np.clip(-steepness * (t - midpoint), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(z))


def latent_gases(t_hours, spoil_rate):
    """
    Three hidden drivers, each roughly 0 (absent) to 1 (strong).

    spoil_rate = 1 is the reference tender-coconut timeline.
    Larger spoil_rate moves the same events earlier.
    """
    rate = np.maximum(spoil_rate, 0.25)
    ethanol = sigmoid(t_hours, 3.0 / rate, 1.5 * rate) * (
        1.0 - 0.35 * sigmoid(t_hours, 9.0 / rate, 0.7 * rate)
    )
    voc = sigmoid(t_hours, 6.0 / rate, 1.05 * rate)
    acetic = sigmoid(t_hours, 8.2 / rate, 0.85 * rate)
    return ethanol, voc, acetic


def brix_retention(t_hours, spoil_rate):
    """Fraction of the fill Brix still in the liquid."""
    rate = np.maximum(spoil_rate, 0.25)
    return BRIX_RETENTION_FLOOR + (1.0 - BRIX_RETENTION_FLOOR) * np.exp(
        -0.08 * rate * t_hours
    )


def ph_score(ph):
    score = (ph - PH_SCORE_LOW) / (PH_SCORE_HIGH - PH_SCORE_LOW) * 100.0
    return np.clip(score, 0.0, 100.0)


def brix_score(brix, brix_initial):
    retention = brix / brix_initial
    score = (retention - BRIX_RETENTION_FLOOR) / (1.0 - BRIX_RETENTION_FLOOR) * 100.0
    return np.clip(score, 0.0, 100.0)


def sensory_score(sensory):
    return (sensory - 1.0) / 8.0 * 100.0


def freshness_index(ph_s, brix_s, sensory_s):
    """FI = 0.40*pH score + 0.30*Brix score + 0.30*sensory score."""
    return 0.40 * ph_s + 0.30 * brix_s + 0.30 * sensory_s


def freshness_class(fi):
    """Map a Freshness Index to the four study classes."""
    out = np.empty(np.shape(fi), dtype=object)
    out[fi >= 75] = "Fresh"
    out[(fi >= 50) & (fi < 75)] = "Mild"
    out[(fi >= 25) & (fi < 50)] = "Moderate"
    out[fi < 25] = "Spoiled"
    return out


def time_window(hour):
    if hour <= 0:
        return "T0_fresh"
    if hour <= 2:
        return "ethanol_2_to_4h"
    if hour <= 6:
        return "borderline_4_to_6h"
    if hour <= 8:
        return "unsafe_near_8h"
    return "late_24h"


def reference_timeline(spoil_rate=1.0, ph0=5.35, brix0=5.60, sensory0=8.7):
    """Noise-free coconut curve used to check the science targets."""
    rows = []
    for t in list(PROTOCOL_HOURS) + [3, 5, 9, 12, 16]:
        ethanol, voc, acetic = latent_gases(t, spoil_rate)
        ph = ph0 - 0.35 * ethanol - 1.05 * acetic
        brix = brix0 * brix_retention(t, spoil_rate)
        mix = 0.20 * ethanol + 0.45 * voc + 0.35 * acetic
        sensory = sensory0 - 7.4 * mix
        fi = freshness_index(ph_score(ph), brix_score(brix, brix0), sensory_score(sensory))
        rows.append(
            {
                "time_h": t,
                "ethanol": float(ethanol),
                "voc": float(voc),
                "acetic": float(acetic),
                "ph": float(ph),
                "brix": float(brix),
                "sensory": float(sensory),
                "freshness_index": float(fi),
                "freshness_class": str(freshness_class(np.array(fi))),
            }
        )
    return pd.DataFrame(rows).sort_values("time_h").reset_index(drop=True)


def assert_reference_science(curve: pd.DataFrame):
    """Lock the reference timeline to the spoilage story in the README."""
    by_t = curve.set_index("time_h")

    def row(t):
        return by_t.loc[t]

    checks = [
        (row(0)["freshness_class"] == "Fresh" and row(0)["freshness_index"] > 85),
        (row(2)["freshness_class"] == "Fresh" and row(2)["freshness_index"] > 80),
        (row(4)["freshness_class"] == "Mild" and 65 <= row(4)["freshness_index"] < 75),
        (row(6)["freshness_class"] == "Mild" and 50 <= row(6)["freshness_index"] < 70),
        (row(8)["freshness_class"] == "Moderate" and 25 <= row(8)["freshness_index"] < 50),
        (row(24)["freshness_class"] == "Spoiled" and row(24)["freshness_index"] < 24),
        (row(3)["ethanol"] > row(1)["ethanol"] if 1 in by_t.index else row(3)["ethanol"] > row(0)["ethanol"]),
        (row(6)["voc"] > row(2)["voc"]),
        (row(9)["acetic"] > row(4)["acetic"]),
        (row(4)["acetic"] < 0.15),
        (row(2)["ethanol"] > row(0)["ethanol"]),
    ]
    # Ethanol at the 2–4 h region is already rising; acetic is still small.
    if not all(checks):
        print(curve.to_string(index=False))
        raise SystemExit("Reference timeline does not match the spoilage story.")


def hours_until_spoiled(spoil_rate, ph0, brix0, sensory0):
    """
    Hours from t = 0 until FI drops below 25 on the noise-free curve.
    The search uses a 0.25 h grid out to 36 h.
    """
    grid = np.arange(0.0, 36.01, 0.25)
    ethanol, voc, acetic = latent_gases(grid, spoil_rate)
    ph = ph0 - 0.35 * ethanol - 1.05 * acetic
    brix = brix0 * brix_retention(grid, spoil_rate)
    mix = 0.20 * ethanol + 0.45 * voc + 0.35 * acetic
    sensory = sensory0 - 7.4 * mix
    fi = freshness_index(ph_score(ph), brix_score(brix, brix0), sensory_score(sensory))
    spoiled = np.where(fi < 25)[0]
    if len(spoiled) == 0:
        return 36.0
    return float(grid[spoiled[0]])


def _clip_adc(value):
    return int(np.clip(np.rint(value), 0, 4095))


def mox_adc(signal, sensitivity, gain, drift, rh_percent, rng):
    """
    Phenomenological MQ / MiCS readout.

    Clean air (signal 0, drift 1) sits near a mid-low ADC count. More target
    gas lowers the sensor resistance and raises the divider voltage, so the
    ADC count rises. This is the usual module wiring (heater on 5 V, analog
    pin through a load resistor). It is not a factory ppm curve.
    """
    rs = 1.0 / (1.0 + sensitivity * gain * signal)
    rs *= drift
    # These metal-oxide sensors also move when the air is wetter.
    rs *= np.clip(1.0 - 0.22 * ((rh_percent - 65.0) / 30.0), 0.55, 1.35)
    rs = np.maximum(rs, 0.05)
    vfrac = 1.0 / (rs + 1.0)  # load resistor = 1 in the same units as Rs
    adc = 780 + (vfrac - 0.5) * 6800
    adc = adc + rng.normal(0.0, 70.0)
    return adc


def average_reads(draw_once, n=3):
    """The firmware logs the mean of a short stable burst. Mirror that here."""
    samples = [draw_once() for _ in range(n)]
    return float(np.mean(samples))


def sensor_snapshot(ethanol, voc, acetic, rh, drift, gain, rng, disturbance, baseline=None):
    """One settled headspace reading, averaged over 3 noisy subsamples."""
    # A little coconut aroma is present even while fermentation gases are low.
    aroma = 0.035
    mq3_signal = 1.00 * ethanol + 0.20 * voc + 0.05 * acetic
    mq135_signal = 0.35 * ethanol + 0.75 * voc + 0.65 * acetic
    mics_signal = 0.50 * ethanol + 0.80 * voc + 0.15 * acetic
    tvoc_signal = 0.45 * ethanol + 1.00 * (voc + aroma) + 0.10 * acetic
    eco2_signal = 0.55 * ethanol + 0.50 * voc + 0.25 * acetic + 0.5 * aroma
    bme_signal = 0.25 * ethanol + 0.90 * (voc + aroma) + 0.20 * acetic

    def draw():
        mq3 = mox_adc(mq3_signal, 3.2, gain["mq3"], drift["mq3"], rh, rng)
        mq135 = mox_adc(mq135_signal, 2.6, gain["mq135"], drift["mq135"], rh, rng)
        mics = mox_adc(mics_signal, 2.8, gain["mics"], drift["mics"], rh, rng)
        tvoc = (40.0 + 5200.0 * tvoc_signal) * gain["sgp"] * drift["sgp"]
        tvoc *= rng.normal(1.0, 0.04)
        eco2 = 400.0 + 3200.0 * eco2_signal * gain["sgp"] * drift["sgp"]
        eco2 *= rng.normal(1.0, 0.03)
        gas_ohm = 180000.0 / (1.0 + 7.0 * bme_signal)
        gas_ohm *= gain["bme"] * drift["bme"] * rng.normal(1.0, 0.04)
        return {
            "mq3_adc": mq3,
            "mq135_adc": mq135,
            "mics5524_adc": mics,
            "sgp30_tvoc_ppb": tvoc,
            "sgp30_eco2_ppm": eco2,
            "bme688_gas_ohm": gas_ohm,
        }

    keys = [
        "mq3_adc",
        "mq135_adc",
        "mics5524_adc",
        "sgp30_tvoc_ppb",
        "sgp30_eco2_ppm",
        "bme688_gas_ohm",
    ]
    acc = {key: [] for key in keys}
    for _ in range(3):
        sample = draw()
        for key in keys:
            acc[key].append(sample[key])
    reading = {key: float(np.mean(values)) for key, values in acc.items()}

    if disturbance:
        # A lid was off for a moment. Headspace is pulled part-way back to room air.
        if baseline is None:
            raise ValueError("disturbance requested before baseline")
        for key in keys:
            reading[key] = 0.75 * reading[key] + 0.25 * baseline[key]

    reading["mq3_adc"] = _clip_adc(reading["mq3_adc"])
    reading["mq135_adc"] = _clip_adc(reading["mq135_adc"])
    reading["mics5524_adc"] = _clip_adc(reading["mics5524_adc"])
    reading["sgp30_tvoc_ppb"] = max(0.0, reading["sgp30_tvoc_ppb"])
    reading["sgp30_eco2_ppm"] = max(400.0, reading["sgp30_eco2_ppm"])
    reading["bme688_gas_ohm"] = max(1000.0, reading["bme688_gas_ohm"])
    return reading


def empty_room_baseline(rh, gain, rng):
    """Room-air baseline taken before the containers are measured."""
    drift = {name: 1.0 for name in ("mq3", "mq135", "mics", "sgp", "bme")}
    return sensor_snapshot(0.0, 0.0, 0.0, rh, drift, gain, rng, disturbance=False)


def normalise(reading, baseline):
    def ratio(key):
        base = baseline[key]
        if abs(base) < 1e-6:
            return 0.0
        return reading[key] / base

    tvoc = reading["sgp30_tvoc_ppb"]
    eco2 = reading["sgp30_eco2_ppm"]
    mq3 = reading["mq3_adc"]
    mq135 = reading["mq135_adc"]
    return {
        "sgp30_tvoc_norm": ratio("sgp30_tvoc_ppb"),
        "sgp30_eco2_norm": ratio("sgp30_eco2_ppm"),
        "bme688_gas_norm": ratio("bme688_gas_ohm"),
        "mq135_norm": ratio("mq135_adc"),
        "mq3_norm": ratio("mq3_adc"),
        "mics5524_norm": ratio("mics5524_adc"),
        "mq3_over_mq135": mq3 / mq135 if mq135 else 0.0,
        "tvoc_over_eco2": tvoc / eco2 if eco2 else 0.0,
    }


def make_batches(rng, substrate, n_batches, id_prefix, rate_multiplier, brix_mean, brix_sd, ph_mean):
    rows = []
    for index in range(1, n_batches + 1):
        batch_id = f"{id_prefix}-{index:03d}"
        temp_c = float(np.clip(rng.normal(30.0, 1.4), 26.0, 34.0))
        rh = float(np.clip(rng.normal(68.0, 6.0), 52.0, 88.0))
        base_rate = float(np.exp(rng.normal(0.0, 0.16))) * rate_multiplier
        spoil_rate = base_rate * float(np.exp(0.05 * (temp_c - 30.0)))
        ph0 = float(np.clip(rng.normal(ph_mean, 0.08), 4.9, 5.7))
        brix0 = float(np.clip(rng.normal(brix_mean, brix_sd), brix_mean - 3 * brix_sd, brix_mean + 3 * brix_sd))
        sensory0 = float(np.clip(rng.normal(8.7, 0.25), 8.0, 9.0))
        t_spoil = hours_until_spoiled(spoil_rate, ph0, brix0, sensory0)

        gain = {
            "mq3": float(rng.lognormal(0.0, 0.05)),
            "mq135": float(rng.lognormal(0.0, 0.05)),
            "mics": float(rng.lognormal(0.0, 0.05)),
            "sgp": float(rng.lognormal(0.0, 0.04)),
            "bme": float(rng.lognormal(0.0, 0.06)),
        }
        drift_slope = {
            "mq3": float(rng.normal(0.0, 0.05)),
            "mq135": float(rng.normal(0.0, 0.05)),
            "mics": float(rng.normal(0.0, 0.05)),
            "sgp": float(rng.normal(0.0, 0.04)),
            "bme": float(rng.normal(0.0, 0.05)),
        }
        baseline = empty_room_baseline(rh, gain, rng)

        for replicate in range(1, REPLICATES + 1):
            headspace = float(np.clip(rng.normal(1.0, 0.035), 0.9, 1.1))
            for hour in PROTOCOL_HOURS:
                ethanol, voc, acetic = latent_gases(hour, spoil_rate)
                # Small container-to-container difference in headspace concentration.
                ethanol_r = float(np.clip(ethanol * headspace, 0.0, 1.3))
                voc_r = float(np.clip(voc * headspace, 0.0, 1.3))
                acetic_r = float(np.clip(acetic * headspace, 0.0, 1.3))

                ph = ph0 - 0.35 * ethanol_r - 1.05 * acetic_r + rng.normal(0.0, 0.04)
                brix = brix0 * brix_retention(hour, spoil_rate) + rng.normal(0.0, 0.08 if substrate == "coconut_water" else 0.2)
                mix = 0.20 * ethanol_r + 0.45 * voc_r + 0.35 * acetic_r
                sensory = sensory0 - 7.4 * mix + rng.normal(0.0, 0.35)

                ph_r = round(float(np.clip(ph, 3.2, 6.2)), 2)
                brix_r = round(float(max(0.5, brix)), 2)
                brix0_r = round(brix0, 2)
                sensory_r = int(np.clip(np.rint(sensory), 1, 9))

                ph_s = float(ph_score(ph_r))
                brix_s = float(brix_score(brix_r, brix0_r))
                sensory_s = float(sensory_score(sensory_r))
                fi = float(freshness_index(ph_s, brix_s, sensory_s))
                label = str(freshness_class(np.array(fi)))

                drift = {name: 1.0 + slope * (hour / 24.0) for name, slope in drift_slope.items()}
                disturbed = bool(rng.random() < 0.04 and hour > 0)
                reading = sensor_snapshot(
                    ethanol_r, voc_r, acetic_r, rh, drift, gain, rng, disturbed, baseline
                )
                norms = normalise(reading, baseline)

                heat = 0.7 * acetic_r
                bme_temp = temp_c + heat + float(rng.normal(0.0, 0.15))
                bme_rh = float(np.clip(rh + 2.0 + rng.normal(0.0, 1.2), 40.0, 95.0))
                pressure = float(rng.normal(1012.5, 1.1))

                rows.append(
                    {
                        "data_source": "synthetic",
                        "simulation_version": VERSION,
                        "substrate": substrate,
                        "batch_id": batch_id,
                        "replicate": replicate,
                        "container_id": f"{batch_id}-R{replicate}",
                        "sample_volume_ml": SAMPLE_VOLUME_ML,
                        "container_volume_ml": CONTAINER_VOLUME_ML,
                        "equilibration_min": EQUILIBRATION_MIN,
                        "time_h": hour,
                        "time_window": time_window(hour),
                        "is_borderline_window": int(hour in (4, 6)),
                        "temp_ambient_c": round(temp_c, 2),
                        "rh_ambient_pct": round(rh, 2),
                        "ph": ph_r,
                        "brix": brix_r,
                        "brix_initial": brix0_r,
                        "sensory_1to9": sensory_r,
                        "ph_score": round(ph_s, 4),
                        "brix_score": round(brix_s, 4),
                        "sensory_score": round(sensory_s, 4),
                        "freshness_index": round(fi, 4),
                        "freshness_class": label,
                        "hours_to_spoilage": round(max(0.0, t_spoil - hour), 3),
                        "sgp30_tvoc_ppb": round(reading["sgp30_tvoc_ppb"], 2),
                        "sgp30_eco2_ppm": round(reading["sgp30_eco2_ppm"], 2),
                        "bme688_gas_ohm": round(reading["bme688_gas_ohm"], 1),
                        "bme688_temp_c": round(bme_temp, 3),
                        "bme688_rh_pct": round(bme_rh, 2),
                        "bme688_pressure_hpa": round(pressure, 2),
                        "mq135_adc": reading["mq135_adc"],
                        "mq3_adc": reading["mq3_adc"],
                        "mics5524_adc": reading["mics5524_adc"],
                        "mics5524_status": "simulated_expected_response_real_GPIO32_reads_0",
                        **{key: round(value, 6) for key, value in norms.items()},
                        "sim_ethanol": round(float(ethanol_r), 6),
                        "sim_voc": round(float(voc_r), 6),
                        "sim_acetic": round(float(acetic_r), 6),
                        "sim_spoil_rate": round(spoil_rate, 6),
                        "sim_disturbance": int(disturbed),
                    }
                )
    return rows


def assert_table(df: pd.DataFrame):
    if not (df["data_source"] == "synthetic").all():
        raise SystemExit("A row is missing the synthetic label.")
    if set(df["time_h"].unique()) != set(PROTOCOL_HOURS):
        raise SystemExit("Protocol hours are missing.")
    if sorted(df["replicate"].unique()) != [1, 2, 3]:
        raise SystemExit("Expected 3 replicates.")

    recomputed = freshness_index(
        df["ph_score"].to_numpy(),
        df["brix_score"].to_numpy(),
        df["sensory_score"].to_numpy(),
    )
    if np.max(np.abs(recomputed - df["freshness_index"].to_numpy())) > 1e-3:
        raise SystemExit("Freshness Index column does not match the published formula.")

    classes = freshness_class(df["freshness_index"].to_numpy())
    if not np.array_equal(classes, df["freshness_class"].to_numpy()):
        raise SystemExit("Class column does not match the FI bins.")

    coconut = df[df["substrate"] == "coconut_water"]
    counts = coconut["freshness_class"].value_counts()
    for name in ("Fresh", "Mild", "Moderate", "Spoiled"):
        if counts.get(name, 0) < 40:
            raise SystemExit(f"Coconut class {name} has too few rows: {counts.to_dict()}")

    # Borderline clock times should not collapse to a single class.
    border = coconut[coconut["is_borderline_window"] == 1]
    if border["freshness_class"].nunique() < 2:
        raise SystemExit("Borderline window has only one class; rate spread is too small.")


def kinetics_frame():
    """Smooth reference curve for the README figure (rate = 1, no noise)."""
    hours = np.arange(0.0, 24.01, 0.5)
    ethanol, voc, acetic = latent_gases(hours, 1.0)
    ph0, brix0, sensory0 = 5.35, 5.60, 8.7
    ph = ph0 - 0.35 * ethanol - 1.05 * acetic
    brix = brix0 * brix_retention(hours, 1.0)
    mix = 0.20 * ethanol + 0.45 * voc + 0.35 * acetic
    sensory = sensory0 - 7.4 * mix
    fi = freshness_index(ph_score(ph), brix_score(brix, brix0), sensory_score(sensory))
    labels = freshness_class(fi)
    return pd.DataFrame(
        {
            "data_source": "synthetic",
            "time_h": hours,
            "sim_ethanol": ethanol,
            "sim_voc": voc,
            "sim_acetic": acetic,
            "ph": ph,
            "brix": brix,
            "sensory_1to9": sensory,
            "freshness_index": fi,
            "freshness_class": labels,
        }
    )


def main():
    rng = np.random.default_rng(SEED)
    curve = reference_timeline()
    assert_reference_science(curve)
    print("Reference tender-coconut timeline (noise-free, spoil_rate = 1)")
    show = curve[curve["time_h"].isin(PROTOCOL_HOURS)][
        ["time_h", "ethanol", "voc", "acetic", "ph", "brix", "sensory", "freshness_index", "freshness_class"]
    ]
    print(show.to_string(index=False, float_format=lambda v: f"{v:0.2f}"))

    coconut_rows = make_batches(
        rng,
        substrate="coconut_water",
        n_batches=N_COCONUT_BATCHES,
        id_prefix="CW",
        rate_multiplier=1.0,
        brix_mean=5.6,
        brix_sd=0.28,
        ph_mean=5.35,
    )
    sugarcane_rows = make_batches(
        rng,
        substrate="sugarcane_juice",
        n_batches=N_SUGARCANE_BATCHES,
        id_prefix="SJ",
        rate_multiplier=1.35,
        brix_mean=16.5,
        brix_sd=0.7,
        ph_mean=5.15,
    )
    coconut = pd.DataFrame(coconut_rows)
    sugarcane = pd.DataFrame(sugarcane_rows)
    combined = pd.concat([coconut, sugarcane], ignore_index=True)
    assert_table(combined)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    coconut.to_csv(DATA_DIR / "coconut_water_synthetic.csv", index=False)
    sugarcane.to_csv(DATA_DIR / "sugarcane_juice_synthetic.csv", index=False)
    combined.to_csv(DATA_DIR / "combined_synthetic.csv", index=False)
    kinetics_frame().to_csv(DATA_DIR / "reference_kinetics_synthetic.csv", index=False)

    card = {
        "data_source": "synthetic",
        "not_laboratory_measurements": True,
        "simulation_version": VERSION,
        "seed": SEED,
        "formula": "FI = 0.40*ph_score + 0.30*brix_score + 0.30*sensory_score",
        "classes": {
            "Fresh": "75-100",
            "Mild": "50-74",
            "Moderate": "25-49",
            "Spoiled": "0-24",
        },
        "protocol_hours": list(PROTOCOL_HOURS),
        "sample_volume_ml": SAMPLE_VOLUME_ML,
        "container_volume_ml": CONTAINER_VOLUME_ML,
        "equilibration_min": EQUILIBRATION_MIN,
        "replicates_per_batch": REPLICATES,
        "n_coconut_batches": N_COCONUT_BATCHES,
        "n_sugarcane_batches": N_SUGARCANE_BATCHES,
        "n_rows": int(len(combined)),
        "mics5524": (
            "Simulated values are the response expected from a working MiCS-5524. "
            "The ESP32 on the MB-102 currently reads 0 on GPIO32."
        ),
        "roadmap_not_generated": ["idli_dosa_batter", "palmyrah_neera"],
        "class_counts": combined.groupby(["substrate", "freshness_class"]).size().astype(int).to_dict(),
    }
    # JSON objects need string keys.
    card["class_counts"] = {
        f"{substrate}|{label}": int(n)
        for (substrate, label), n in combined.groupby(["substrate", "freshness_class"]).size().items()
    }
    (DATA_DIR / "dataset_card.json").write_text(json.dumps(card, indent=2) + "\n")

    print("\nCoconut water class counts")
    print(coconut["freshness_class"].value_counts().to_string())
    print("\nCoconut water class by hour")
    print(pd.crosstab(coconut["time_h"], coconut["freshness_class"]).to_string())
    print("\nSugarcane juice class by hour")
    print(pd.crosstab(sugarcane["time_h"], sugarcane["freshness_class"]).to_string())
    print(f"\nWrote {len(combined)} synthetic rows to {DATA_DIR}")


if __name__ == "__main__":
    main()
