# ESP32 reference firmware

This folder is the reference sketch for the bench that was wired: an ESP32 on an MB-102 breadboard, one container headspace at a time. The operator moves the board. The sketch does not switch between containers by itself.

It logs each settled reading to the serial monitor, to Firebase (so the existing collection pages can show it), and to a Google Sheet once you paste a deployed Apps Script URL into `secrets.h`.

The sketch is meant to be read. Start at the top of `enose_esp32/enose_esp32.ino`.

## Parts and pins

| Part | Connects to | Notes |
| --- | --- | --- |
| ESP32 Dev Module | USB, for power and serial | Board setting: **ESP32 Dev Module** |
| SGP30 | I2C SDA **GPIO 21**, SCL **GPIO 22**, 3.3 V, GND | Address 0x58. TVOC and equivalent CO₂ |
| BME688 | Same I2C bus, address **0x76**, 3.3 V, GND | Temperature, humidity, pressure, gas resistance. The sketch calls `beginReading()` / `endReading()` |
| MQ-135 module | Analog out → **GPIO 35**, heater 5 V, GND | Broad air-quality gases. GPIO 35 is ADC1, so it still works after Wi-Fi starts |
| MQ-3 module | Analog out → **GPIO 34**, heater 5 V, GND | Alcohol / ethanol |
| MiCS-5524 module | Analog out → **GPIO 32**, heater per its module, GND | **Known issue: this pin currently reads 0.** The sketch still reads it and sets `mics_fault` |
| DHT12 | Data → **GPIO 4**, 3.3 V, GND | Optional single-wire sensor. On this board the temperature does not match the BME688. Set `ENABLE_DHT12` to `0` in the sketch to leave it out. Humidity compensation uses the BME688 either way |
| Optional button | **GPIO 13** to GND | In manual mode, each press takes a reading and moves on to the next container number. Serial commands work without the button |

Keep every ESP32 pin at or below 3.3 V. If a sensor module's analog pin can swing up to 5 V, put a divider in front of the ESP32: 15 kΩ from the module pin to the GPIO, and 22 kΩ from the GPIO to GND. That brings 5 V down to about 3.0 V.

MQ heaters belong on the 5 V rail of the MB-102, not on the ESP32's 3.3 V pin.

## Libraries

In the Arduino IDE Library Manager, install:

1. **Adafruit SGP30**
2. **Adafruit BME680** (this is the library the BME688 uses for `beginReading()` / `endReading()`)
3. **Adafruit Unified Sensor**, if the IDE does not install it automatically

Board package: Espressif ESP32, core **2.0.x** (2.0.17 is a safe pick). Core 3.x renames some analog functions; the sketch tries to call the core 3 name when it sees one.

## Secrets

```bash
cd firmware/enose_esp32
cp secrets.h.example secrets.h
```

Edit `secrets.h`:

- Phone hotspot names, in the order the board should try them. The phone you carry goes first.
- `FIREBASE_DATABASE_URL`: copy `databaseURL` from `eNose_v4_final.html`.
- `FIREBASE_AUTH`: leave empty only while the database rules allow the write. A database secret goes here later. Do not commit it.
- `SHEETS_URL`: the `/exec` URL from the Apps Script deployment below.
- `NTFY_TOPIC`: a long private topic you subscribe to in the ntfy app. Anyone who knows the topic can read the alerts.

`secrets.h` is listed in `.gitignore`.

## Google Sheet

1. Create a sheet.
2. Extensions → Apps Script, paste `firmware/apps_script/Code.gs`, and set `SPREADSHEET_ID`.
3. Deploy → New deployment → Web app. Execute as **Me**. Access: **Anyone** (the ESP32 cannot sign in to Google).
4. Copy the URL ending in `/exec` into `SHEETS_URL`.

Treat that URL as a password.

## Upload

1. Tools → Board → ESP32 Dev Module. Upload speed 115200. Port: the board's serial port.
2. If upload never starts, use the BOOT / EN sequence printed at the top of the sketch: hold BOOT, tap EN, release BOOT only after the IDE prints `Writing at 0x00001000`.
3. Open Serial Monitor at **115200** baud.

## What the serial commands do

| Key | Action |
| --- | --- |
| `?` | Help |
| `W` | Warm-up and baseline status |
| `B` | Room-air baseline. Do this with no sample under the sensors. Later readings are divided by it |
| `A` | **SOLO AUTO.** One container, a reading at hour 0 and then every hour through hour 12 (13 readings). Leave the board on that headspace |
| `M` | **BATCH MANUAL.** Three containers. You decide when each one is read |
| `1` `2` `3` | Read that container now |
| `S` | Print the last reading |
| `X` | Abort a long wait |

The study schedule (0, 2, 4, 6, 8 and 24 hours) is not the solo timer. For that schedule, use manual reads at those clock times. The solo mode is the unattended hourly run.

A reading is logged when three samples in a row agree within 3% on TVOC, equivalent CO₂, BME gas resistance, MQ-135 and MQ-3. The MiCS channel is not part of that gate, because a dead pin would otherwise block the whole run. If the gate is not met, the sketch still logs the average and marks `stable` false.

SGP30 readings are ignored for the gate until the sensor has been running for 15 seconds. The MQ warm-up gate is 3 minutes. That is a minimum, not the multi-hour burn-in in the MQ datasheets.

## What gets uploaded

One JSON object is written three places when those URLs are filled in:

- `PUT .../live/<batch id>.json` — the node `eNose_v4_final.html` and `eNose_Firebase_GUI.html` already listen to. Short names `bme`, `sgp`, `mics`, `co2`, `temp`, `rh` are filled from the BME688, the SGP30 and the MiCS ADC so those pages can move.
- `POST .../readings.json` — a log that keeps every reading.
- `POST` to the Apps Script URL — one new row on the `readings` tab.

Phone alerts go to `https://ntfy.sh/<your topic>` only after you replace the placeholder topic.

The HTTPS client in this reference sketch does not check server certificates (`setInsecure()`). That is acceptable for a lab logger on your own phone hotspot. Pin a certificate before you would trust the link with anything private.

## Known hardware issues

- **MiCS-5524 on GPIO 32 reads 0.** Heater supply, ground, and the analog wire are the things to re-check. Until it moves, treat that column as missing. The simulated dataset models the response a working sensor would give, and says so in the column `mics5524_status`.
- **DHT12 temperature is wrong** compared with the BME688. The BME688 is the temperature and humidity source. The DHT12 can be removed.
