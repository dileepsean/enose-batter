/*
 * eNose reference firmware — ESP32 headspace logger
 * -------------------------------------------------
 * Project: low-cost electronic nose for beverage spoilage.
 * Author:  Dr. Y. Dileepsean, with the research group at Dr. NTR College of
 *          Food Science and Technology, Bapatla.
 *
 * This is a reference implementation of the bench that was actually wired:
 * an ESP32 on an MB-102 breadboard, reading one container headspace at a
 * time. The operator moves the board from container to container. The sketch
 * uploads each settled reading to Firebase and, if configured, to a Google
 * Sheet, and it can ping a phone through ntfy.sh.
 *
 * It is not a calibrated gas analyser. "Calibration" here means a room-air
 * baseline: later readings are divided by that baseline. It does not convert
 * ADC counts into certified ppm.
 *
 * Upload tip (ESP32 Dev Module), if the IDE sits on "Connecting..." :
 *   1. Hold the BOOT button.
 *   2. Tap the EN button (some boards say RST) and release EN.
 *   3. Release BOOT only after the IDE prints "Writing at 0x00001000".
 *
 * Libraries (Arduino Library Manager):
 *   - Adafruit SGP30
 *   - Adafruit BME680          (the BME688 uses this library)
 *   - Adafruit Unified Sensor  (installed as a dependency)
 * Board: ESP32 Dev Module, Arduino-ESP32 core 2.0.x recommended.
 *
 * Copy secrets.h.example to secrets.h before compiling.
 */

#include <Wire.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <time.h>
#include <Adafruit_SGP30.h>
#include <Adafruit_BME680.h>
#include "secrets.h"

// ---------------------------------------------------------------------------
// Wiring. These match the board on the bench.
// ADC1 pins are used on purpose: ADC2 pins stop working once Wi-Fi starts.
// ---------------------------------------------------------------------------
static const int PIN_I2C_SDA = 21;   // SGP30 and BME688 share this bus
static const int PIN_I2C_SCL = 22;
static const uint8_t BME688_ADDRESS = 0x76;
static const int PIN_MQ135 = 35;     // analog, input-only
static const int PIN_MQ3 = 34;       // analog, input-only
static const int PIN_MICS5524 = 32;  // analog. On this breadboard the pin reads 0.
static const int PIN_DHT12 = 4;      // optional single-wire. Temperature is not trusted.
static const int PIN_NEXT_BUTTON = 13; // optional. Serial commands work without it.

// SGP30 will not report a useful TVOC until it has been running for 15 s.
// MQ heaters need longer. The datasheet burn-in is many hours; three minutes
// is only the minimum this sketch enforces before a baseline is allowed.
static const uint32_t SGP30_WARMUP_MS = 15000;
static const uint32_t HEATER_WARMUP_MS = 180000;
static const uint32_t SAMPLE_PERIOD_MS = 1000; // SGP30 wants about 1 Hz
static const int STABLE_COUNT = 3;
static const float STABLE_FRACTION = 0.03f;   // 3 percent of the previous sample
static const int STABLE_MAX_TRIES = 24;
static const int MICS_FAULT_ADC = 5;           // a live MiCS sits far above this
static const int SOLO_LAST_HOUR = 12;          // readings at hour 0, 1, ... 12

// Set to 0 to compile the sketch without the DHT12 reader.
#define ENABLE_DHT12 1

// ---------------------------------------------------------------------------
// SensorData is declared before every function. The Arduino IDE inserts
// function prototypes above the first function; the struct has to be visible
// to those prototypes, so it stays here and not down at the bottom.
// ---------------------------------------------------------------------------
struct SensorData {
  char mode[16];
  char logged_at[24];
  int container;          // 0 = room-air baseline, 1..3 = a study container
  int hour_index;         // 0 at the first reading of a solo run
  bool stable;
  bool mics_fault;
  bool dht_valid;
  bool dht_disagrees_with_bme;

  float sgp30_tvoc_ppb;
  float sgp30_eco2_ppm;
  float bme688_gas_ohm;
  float bme688_temp_c;
  float bme688_rh_pct;
  float bme688_pressure_hpa;
  int mq135_adc;
  int mq3_adc;
  int mics5524_adc;
  float dht12_temp_c;
  float dht12_rh_pct;

  float sgp30_tvoc_norm;
  float sgp30_eco2_norm;
  float bme688_gas_norm;
  float mq135_norm;
  float mq3_norm;
  float mics5524_norm;
  float mq3_over_mq135;

  // Short names the existing collection pages already display.
  float bme_kOhm;
  float sgp;
  int mics;
  float co2;
  float temp;
  float rh;
};

enum RunMode { MODE_IDLE = 0, MODE_MANUAL, MODE_SOLO };

Adafruit_SGP30 sgp;
Adafruit_BME680 bme;

SensorData gBaseline;
SensorData gLast;
bool gHaveBaseline = false;
bool gHaveLast = false;
bool gSensorsReady = false;
bool gWarmedUp = false;
uint32_t gSgpStartedMs = 0;
RunMode gMode = MODE_IDLE;
int gManualContainer = 1;
bool gAbortWait = false;

// Prototypes. Bodies are below setup() and loop().
bool connectWifi();
bool startSensors();
void scanI2cBus();
void prepareAdcPins();
void runHeaterWarmup();
bool readOnce(SensorData &reading);
bool readStable(SensorData &reading);
bool readBme688(SensorData &reading);
bool readDht12(float &tempC, float &rh);
void applyBaseline(SensorData &reading);
void stampReading(SensorData &reading, const char *mode, int container, int hourIndex);
bool uploadReading(const SensorData &reading);
bool postBody(const char *url, const char *method, const char *body, bool followRedirect, const char *label);
void notifyPhone(const SensorData &reading);
int fillJson(const SensorData &reading, char *buf, size_t len);
void printReading(const SensorData &reading);
void printHelp();
void handleCommand(char command);
bool waitWithHeartbeat(uint32_t durationMs, const char *reason);
float safeDiv(float value, float baseline);
bool closeEnough(float now, float previous, float floorValue);
int readAdc(int pin);
void formatTimestamp(char *out, size_t len);
uint32_t absoluteHumidityMgM3(float tempC, float rhPercent);

void setup() {
  Serial.begin(115200);
  delay(400);
  Serial.println();
  Serial.println("eNose reference firmware");
  Serial.println("If flashing fails: hold BOOT, tap EN, release BOOT after \"Writing at 0x00001000\".");
  Serial.println("This sketch reads one headspace at a time. Move the board yourself.");

  prepareAdcPins();
  pinMode(PIN_NEXT_BUTTON, INPUT_PULLUP);
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  scanI2cBus();

  gSensorsReady = startSensors();
  if (!connectWifi()) {
    Serial.println("No hotspot connected. Readings still print on Serial; uploads will fail.");
  } else {
    configTime(TIME_OFFSET_SECONDS, 0, "pool.ntp.org", "time.nist.gov");
    struct tm info;
    if (getLocalTime(&info, 8000)) {
      Serial.println("Clock synced.");
    } else {
      Serial.println("Clock not synced. logged_at will say unsynced.");
    }
  }

  if (gSensorsReady) {
    runHeaterWarmup();
  }
  printHelp();
}

void loop() {
  while (Serial.available() > 0) {
    char command = Serial.read();
    if (command == '\r' || command == '\n' || command == ' ') {
      continue;
    }
    handleCommand(command);
  }

  // Optional button, active low. In manual mode each press reads the
  // current container, then advances the container number 1 → 2 → 3 → 1.
  static int lastButton = HIGH;
  static uint32_t lastEdgeMs = 0;
  int button = digitalRead(PIN_NEXT_BUTTON);
  if (gMode == MODE_MANUAL && lastButton == HIGH && button == LOW && millis() - lastEdgeMs > 250) {
    lastEdgeMs = millis();
    Serial.printf("Button: reading container %d\n", gManualContainer);
    handleCommand('0' + gManualContainer);
    gManualContainer++;
    if (gManualContainer > 3) {
      gManualContainer = 1;
    }
  }
  lastButton = button;
  delay(20);
}

void printHelp() {
  Serial.println();
  Serial.println("Commands (type one letter and press Enter):");
  Serial.println("  ?   show this help");
  Serial.println("  W   warm-up status");
  Serial.println("  B   take a room-air baseline (do this before the samples)");
  Serial.println("  A   SOLO AUTO: 1 container, one reading each hour for 12 h");
  Serial.println("  M   BATCH MANUAL: 3 containers, you trigger each reading");
  Serial.println("  1   read container 1 now");
  Serial.println("  2   read container 2 now");
  Serial.println("  3   read container 3 now");
  Serial.println("  S   print the last reading again");
  Serial.println("  X   abort a long wait");
  Serial.println("Between containers, use the wait timer on the web page,");
  Serial.println("then move the board to the next headspace and send 1, 2, or 3.");
  Serial.println();
}

void handleCommand(char command) {
  if (command >= 'a' && command <= 'z') {
    command = command - 'a' + 'A';
  }
  if (command == '?') {
    printHelp();
    return;
  }
  if (command == 'X') {
    gAbortWait = true;
    Serial.println("Abort requested.");
    return;
  }
  if (command == 'W') {
    uint32_t sgpAge = millis() - gSgpStartedMs;
    Serial.printf("Heater warm-up done: %s\n", gWarmedUp ? "yes" : "no");
    Serial.printf("SGP30 running for %lu s (minimum %lu s)\n",
                  (unsigned long)(sgpAge / 1000),
                  (unsigned long)(SGP30_WARMUP_MS / 1000));
    Serial.printf("Baseline stored: %s\n", gHaveBaseline ? "yes" : "no");
    return;
  }
  if (command == 'S') {
    if (gHaveLast) {
      printReading(gLast);
    } else {
      Serial.println("No reading yet.");
    }
    return;
  }
  if (!gSensorsReady) {
    Serial.println("Sensors did not start. Check the I2C scan above and reset the board.");
    return;
  }
  if (!gWarmedUp) {
    runHeaterWarmup();
  }

  if (command == 'M') {
    gMode = MODE_MANUAL;
    gManualContainer = 1;
    Serial.println("BATCH MANUAL. Send 1, 2, or 3 when that container is under the sensors.");
    return;
  }
  if (command == 'B') {
    SensorData baseline;
    Serial.println("Baseline: sensors in room air, no sample under them.");
    if (!readStable(baseline)) {
      Serial.println("Baseline failed: the sensors did not return a sample.");
      return;
    }
    if (!baseline.stable) {
      Serial.println("Baseline was not stable. It was still stored. Check the heaters and try B again.");
    }
    stampReading(baseline, "BASELINE", 0, 0);
    gBaseline = baseline;
    gHaveBaseline = true;
    gLast = baseline;
    gHaveLast = true;
    printReading(baseline);
    uploadReading(baseline);
    return;
  }
  if (command == '1' || command == '2' || command == '3') {
    if (!gHaveBaseline) {
      Serial.println("No baseline yet. Put the board in room air and send B first.");
      return;
    }
    int container = command - '0';
    gMode = MODE_MANUAL;
    SensorData reading;
    Serial.printf("Reading container %d. Hold the board at that headspace.\n", container);
    if (!readStable(reading)) {
      Serial.println("No sample. Reading was not uploaded.");
      return;
    }
    stampReading(reading, "BATCH_MANUAL", container, 0);
    gLast = reading;
    gHaveLast = true;
    printReading(reading);
    uploadReading(reading);
    notifyPhone(reading);
    Serial.println("Move the board when you are ready, then send the next container number.");
    return;
  }
  if (command == 'A') {
    if (!gHaveBaseline) {
      Serial.println("Taking a room-air baseline before the 12 h run.");
      handleCommand('B');
      if (!gHaveBaseline) {
        return;
      }
    }
    gMode = MODE_SOLO;
    gAbortWait = false;
    Serial.println("SOLO AUTO. One container. A reading now, then every hour through hour 12.");
    Serial.println("Leave the board on that headspace. Send X to abort a wait.");
    for (int hour = 0; hour <= SOLO_LAST_HOUR; hour++) {
      if (gAbortWait) {
        Serial.println("Solo run aborted.");
        break;
      }
      SensorData reading;
      if (!readStable(reading)) {
        Serial.println("No sample this hour. Send A to start again, or X if you meant to stop.");
        break;
      }
      stampReading(reading, "SOLO_AUTO", 1, hour);
      gLast = reading;
      gHaveLast = true;
      printReading(reading);
      uploadReading(reading);
      notifyPhone(reading);
      if (hour == SOLO_LAST_HOUR) {
        break;
      }
      Serial.printf("Waiting 60 minutes before hour %d.\n", hour + 1);
      if (!waitWithHeartbeat(3600000UL, "solo interval")) {
        Serial.println("Solo run aborted.");
        break;
      }
    }
    gMode = MODE_IDLE;
    Serial.println("Solo run finished.");
    return;
  }

  Serial.println("Unknown command. Send ? for help.");
}

bool startSensors() {
  bool sgpOk = sgp.begin();
  bool bmeOk = bme.begin(BME688_ADDRESS);
  if (!sgpOk) {
    Serial.println("SGP30 not found at I2C 0x58. Check SDA=21, SCL=22, and 3.3 V.");
  }
  if (!bmeOk) {
    Serial.println("BME688 not found at I2C 0x76. Check the address jumper (0x76, not 0x77).");
  }
  if (!sgpOk || !bmeOk) {
    return false;
  }
  bme.setTemperatureOversampling(BME680_OS_8X);
  bme.setHumidityOversampling(BME680_OS_2X);
  bme.setPressureOversampling(BME680_OS_4X);
  bme.setIIRFilterSize(BME680_FILTER_SIZE_3);
  // One heater step. The Adafruit library used for beginReading()/endReading()
  // does not run a multi-step BME688 scan.
  bme.setGasHeater(320, 150);
  gSgpStartedMs = millis();
  Serial.println("SGP30 and BME688 responded.");
  return true;
}

void scanI2cBus() {
  Serial.println("I2C scan (expect SGP30 at 0x58 and BME688 at 0x76):");
  int found = 0;
  for (uint8_t address = 1; address < 127; address++) {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  found 0x%02X\n", address);
      found++;
    }
  }
  if (found == 0) {
    Serial.println("  no devices. Check power and SDA/SCL.");
  }
}

void prepareAdcPins() {
  analogReadResolution(12);
  const int pins[] = {PIN_MQ135, PIN_MQ3, PIN_MICS5524};
  for (int i = 0; i < 3; i++) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    analogSetAttenuation(ADC_11db);
#else
    analogSetPinAttenuation(pins[i], ADC_11db);
#endif
    pinMode(pins[i], INPUT);
  }
}

void runHeaterWarmup() {
  Serial.println("Heater warm-up started (3 min).");
  Serial.println("MQ sensors are far from their datasheet burn-in after 3 min;");
  Serial.println("this wait is only the gate before a baseline is allowed.");
  uint32_t started = millis();
  while (millis() - started < HEATER_WARMUP_MS) {
    SensorData scratch;
    readOnce(scratch);
    uint32_t elapsed = millis() - started;
    uint32_t left = (HEATER_WARMUP_MS - elapsed) / 1000;
    if ((elapsed / 1000) % 15 == 0) {
      Serial.printf("  warm-up, about %lu s left\n", (unsigned long)left);
    }
    while (millis() - started < HEATER_WARMUP_MS && millis() - (started + elapsed) < SAMPLE_PERIOD_MS) {
      if (Serial.available()) {
        // Keep the warm-up going, but remember an abort for later.
        char extra = Serial.peek();
        if (extra == 'X' || extra == 'x') {
          Serial.read();
          gAbortWait = true;
        } else {
          break;
        }
      }
      delay(20);
    }
  }
  gWarmedUp = true;
  Serial.println("Warm-up gate open.");
}

bool readOnce(SensorData &reading) {
  reading = SensorData();
  uint32_t tick = millis();

  if (millis() - gSgpStartedMs < SGP30_WARMUP_MS) {
    // Still call the sensor so its internal clock advances, but mark the
    // numbers as not ready by leaving the caller to look at the clock.
  }
  float tempC = 25.0f;
  float rh = 50.0f;
  bool bmeOk = readBme688(reading);
  if (bmeOk) {
    tempC = reading.bme688_temp_c;
    rh = reading.bme688_rh_pct;
    sgp.setHumidity(absoluteHumidityMgM3(tempC, rh));
  }
  if (!sgp.IAQmeasure()) {
    Serial.println("SGP30 IAQmeasure() failed.");
    return false;
  }
  reading.sgp30_tvoc_ppb = sgp.TVOC;
  reading.sgp30_eco2_ppm = sgp.eCO2;
  reading.mq135_adc = readAdc(PIN_MQ135);
  reading.mq3_adc = readAdc(PIN_MQ3);
  reading.mics5524_adc = readAdc(PIN_MICS5524);

#if ENABLE_DHT12
  float dhtTemp = 0.0f;
  float dhtRh = 0.0f;
  if (readDht12(dhtTemp, dhtRh)) {
    reading.dht_valid = true;
    reading.dht12_temp_c = dhtTemp;
    reading.dht12_rh_pct = dhtRh;
    if (bmeOk && fabs(dhtTemp - reading.bme688_temp_c) > 3.0f) {
      reading.dht_disagrees_with_bme = true;
    }
  }
#endif

  // Keep SGP30 at about 1 Hz even when the BME read was fast.
  while (millis() - tick < SAMPLE_PERIOD_MS) {
    delay(5);
  }
  return bmeOk;
}

bool readBme688(SensorData &reading) {
  // beginReading() starts one forced measurement. endReading() returns false
  // until the heater and the ADCs are finished, then fills the public fields.
  if (!bme.beginReading()) {
    Serial.println("BME688 beginReading() failed.");
    return false;
  }
  uint32_t started = millis();
  while (millis() - started < 1000) {
    if (bme.endReading()) {
      reading.bme688_temp_c = bme.temperature;
      reading.bme688_rh_pct = bme.humidity;
      reading.bme688_pressure_hpa = bme.pressure / 100.0f; // library returns Pascals
      reading.bme688_gas_ohm = bme.gas_resistance;
      return true;
    }
    delay(10);
  }
  Serial.println("BME688 endReading() timed out.");
  return false;
}

bool readStable(SensorData &reading) {
  SensorData history[STABLE_COUNT];
  int stored = 0;
  bool gateOpen = false;
  int goodCount = 0;

  for (int attempt = 0; attempt < STABLE_MAX_TRIES; attempt++) {
    while (millis() - gSgpStartedMs < SGP30_WARMUP_MS) {
      SensorData discard;
      readOnce(discard);
      Serial.println("  SGP30 warm-up still running.");
    }
    SensorData sample;
    if (!readOnce(sample)) {
      continue;
    }
    history[stored % STABLE_COUNT] = sample;
    stored++;
    if (stored < STABLE_COUNT) {
      continue;
    }
    // history[] is a ring. stored is the number of samples ever taken,
    // so the newest sample sits at (stored - 1) % STABLE_COUNT.
    bool neighboursMatch = true;
    for (int i = 0; i < STABLE_COUNT - 1; i++) {
      int newer = stored - 1 - i;
      int older = stored - 2 - i;
      const SensorData &a = history[newer % STABLE_COUNT];
      const SensorData &b = history[older % STABLE_COUNT];
      if (!closeEnough(a.sgp30_tvoc_ppb, b.sgp30_tvoc_ppb, 50.0f) ||
          !closeEnough(a.sgp30_eco2_ppm, b.sgp30_eco2_ppm, 20.0f) ||
          !closeEnough(a.bme688_gas_ohm, b.bme688_gas_ohm, 1000.0f) ||
          !closeEnough((float)a.mq135_adc, (float)b.mq135_adc, 40.0f) ||
          !closeEnough((float)a.mq3_adc, (float)b.mq3_adc, 40.0f)) {
        neighboursMatch = false;
      }
    }
    if (neighboursMatch) {
      gateOpen = true;
      break;
    }
  }

  int used = stored < STABLE_COUNT ? stored : STABLE_COUNT;
  if (used == 0) {
    Serial.println("No samples collected.");
    return false;
  }
  reading = SensorData();
  float tvoc = 0, eco2 = 0, gas = 0, temp = 0, rh = 0, pressure = 0;
  float dhtT = 0, dhtRh = 0;
  int mq135 = 0, mq3 = 0, mics = 0, dhtOk = 0, dhtBad = 0, micsZero = 0;
  for (int i = 0; i < used; i++) {
    int index = (stored - 1 - i);
    if (index < 0) {
      break;
    }
    const SensorData &sample = history[index % STABLE_COUNT];
    tvoc += sample.sgp30_tvoc_ppb;
    eco2 += sample.sgp30_eco2_ppm;
    gas += sample.bme688_gas_ohm;
    temp += sample.bme688_temp_c;
    rh += sample.bme688_rh_pct;
    pressure += sample.bme688_pressure_hpa;
    mq135 += sample.mq135_adc;
    mq3 += sample.mq3_adc;
    mics += sample.mics5524_adc;
    if (sample.mics5524_adc <= MICS_FAULT_ADC) {
      micsZero++;
    }
    if (sample.dht_valid) {
      dhtOk++;
      dhtT += sample.dht12_temp_c;
      dhtRh += sample.dht12_rh_pct;
    }
    if (sample.dht_disagrees_with_bme) {
      dhtBad++;
    }
    goodCount++;
  }
  float n = (float)goodCount;
  reading.sgp30_tvoc_ppb = tvoc / n;
  reading.sgp30_eco2_ppm = eco2 / n;
  reading.bme688_gas_ohm = gas / n;
  reading.bme688_temp_c = temp / n;
  reading.bme688_rh_pct = rh / n;
  reading.bme688_pressure_hpa = pressure / n;
  reading.mq135_adc = (int)lround(mq135 / n);
  reading.mq3_adc = (int)lround(mq3 / n);
  reading.mics5524_adc = (int)lround(mics / n);
  // A stuck-at-zero MiCS must not block the other channels. Flag it and move on.
  reading.mics_fault = (micsZero == goodCount);
  if (reading.mics_fault) {
    Serial.println("MICS-5524 reads ~0. Known issue on GPIO32. Other sensors were still logged.");
  }
  reading.dht_valid = dhtOk > 0;
  if (reading.dht_valid) {
    reading.dht12_temp_c = dhtT / dhtOk;
    reading.dht12_rh_pct = dhtRh / dhtOk;
  }
  reading.dht_disagrees_with_bme = dhtBad > 0;
  reading.stable = gateOpen;
  applyBaseline(reading);
  if (!gateOpen) {
    Serial.println("Stability gate not met (3 samples within 3%). Logging the average anyway.");
  } else {
    Serial.println("Stability gate passed.");
  }
  return true;
}

void applyBaseline(SensorData &reading) {
  if (!gHaveBaseline) {
    return;
  }
  reading.sgp30_tvoc_norm = safeDiv(reading.sgp30_tvoc_ppb, gBaseline.sgp30_tvoc_ppb);
  reading.sgp30_eco2_norm = safeDiv(reading.sgp30_eco2_ppm, gBaseline.sgp30_eco2_ppm);
  reading.bme688_gas_norm = safeDiv(reading.bme688_gas_ohm, gBaseline.bme688_gas_ohm);
  reading.mq135_norm = safeDiv((float)reading.mq135_adc, (float)gBaseline.mq135_adc);
  reading.mq3_norm = safeDiv((float)reading.mq3_adc, (float)gBaseline.mq3_adc);
  reading.mics5524_norm = safeDiv((float)reading.mics5524_adc, (float)gBaseline.mics5524_adc);
  reading.mq3_over_mq135 = safeDiv((float)reading.mq3_adc, (float)reading.mq135_adc);
}

void stampReading(SensorData &reading, const char *mode, int container, int hourIndex) {
  strncpy(reading.mode, mode, sizeof(reading.mode) - 1);
  reading.mode[sizeof(reading.mode) - 1] = '\0';
  reading.container = container;
  reading.hour_index = hourIndex;
  formatTimestamp(reading.logged_at, sizeof(reading.logged_at));
  reading.bme_kOhm = reading.bme688_gas_ohm / 1000.0f;
  reading.sgp = reading.sgp30_eco2_ppm;
  reading.mics = reading.mics5524_adc;
  reading.co2 = reading.sgp30_eco2_ppm;
  reading.temp = reading.bme688_temp_c;
  reading.rh = reading.bme688_rh_pct;
  if (!gHaveBaseline) {
    reading.mq3_over_mq135 = safeDiv((float)reading.mq3_adc, (float)reading.mq135_adc);
  }
}

int readAdc(int pin) {
  long total = 0;
  const int repeats = 8;
  for (int i = 0; i < repeats; i++) {
    total += analogRead(pin);
    delay(2);
  }
  return (int)(total / repeats);
}

bool closeEnough(float now, float previous, float floorValue) {
  float scale = fabs(previous);
  if (scale < floorValue) {
    scale = floorValue;
  }
  return fabs(now - previous) / scale <= STABLE_FRACTION;
}

float safeDiv(float value, float baseline) {
  if (fabs(baseline) < 1e-3f) {
    return 0.0f;
  }
  return value / baseline;
}

uint32_t absoluteHumidityMgM3(float tempC, float rhPercent) {
  // Sensirion's approximation, as used by the Adafruit SGP30 example.
  // setHumidity() expects mg/m^3 × 1000.
  float absolute = 216.7f * ((rhPercent / 100.0f) * 6.112f *
                              exp((17.62f * tempC) / (243.12f + tempC)) /
                              (273.15f + tempC));
  return (uint32_t)(1000.0f * absolute);
}

#if ENABLE_DHT12
static bool waitLevel(int level, uint32_t timeoutUs) {
  uint32_t start = micros();
  while (digitalRead(PIN_DHT12) != level) {
    if (micros() - start > timeoutUs) {
      return false;
    }
  }
  return true;
}

bool readDht12(float &tempC, float &rh) {
  // DHT12 single-wire, same timing idea as a DHT11. GPIO4 on this board has
  // produced temperatures that do not match the BME688. The value is logged
  // and flagged. Humidity compensation uses the BME688 only.
  pinMode(PIN_DHT12, OUTPUT);
  digitalWrite(PIN_DHT12, LOW);
  delay(20);
  digitalWrite(PIN_DHT12, HIGH);
  delayMicroseconds(40);
  pinMode(PIN_DHT12, INPUT_PULLUP);

  if (!waitLevel(LOW, 300) || !waitLevel(HIGH, 300) || !waitLevel(LOW, 300)) {
    pinMode(PIN_DHT12, INPUT);
    return false;
  }
  uint8_t data[5] = {0, 0, 0, 0, 0};
  for (int bit = 0; bit < 40; bit++) {
    if (!waitLevel(HIGH, 120)) {
      return false;
    }
    uint32_t highStart = micros();
    if (!waitLevel(LOW, 200)) {
      return false;
    }
    uint32_t width = micros() - highStart;
    data[bit / 8] <<= 1;
    if (width > 40) {
      data[bit / 8] |= 1;
    }
  }
  uint8_t sum = (uint8_t)(data[0] + data[1] + data[2] + data[3]);
  if (sum != data[4]) {
    return false;
  }
  rh = data[0] + data[1] * 0.1f;
  if (data[2] & 0x80) {
    tempC = -((data[2] & 0x7F) + data[3] * 0.1f);
  } else {
    tempC = data[2] + data[3] * 0.1f;
  }
  return true;
}
#else
bool readDht12(float &tempC, float &rh) {
  (void)tempC;
  (void)rh;
  return false;
}
#endif

bool connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.persistent(false);
  WiFi.setAutoReconnect(false);
  for (int i = 0; i < WIFI_COUNT; i++) {
    Serial.printf("Trying hotspot %d: %s\n", i + 1, WIFI_SSIDS[i]);
    WiFi.disconnect(true);
    delay(100);
    WiFi.begin(WIFI_SSIDS[i], WIFI_PASSES[i]);
    uint32_t started = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - started < WIFI_TIMEOUT_MS) {
      delay(250);
      Serial.print(".");
    }
    Serial.println();
    if (WiFi.status() == WL_CONNECTED) {
      Serial.print("Connected. IP ");
      Serial.println(WiFi.localIP());
      return true;
    }
    Serial.printf("No join on %s\n", WIFI_SSIDS[i]);
  }
  return false;
}

bool waitWithHeartbeat(uint32_t durationMs, const char *reason) {
  uint32_t started = millis();
  uint32_t lastPrint = 0;
  gAbortWait = false;
  while (millis() - started < durationMs) {
    if (gAbortWait) {
      return false;
    }
    while (Serial.available()) {
      char extra = Serial.read();
      if (extra == 'X' || extra == 'x') {
        return false;
      }
    }
    // Keep the SGP30's 1 Hz habit during a long wait so the next reading
    // is not taken on a cold sensor algorithm.
    if (gSensorsReady) {
      sgp.IAQmeasure();
    }
    if (millis() - lastPrint > 60000) {
      lastPrint = millis();
      uint32_t left = (durationMs - (millis() - started)) / 1000;
      Serial.printf("  %s, about %lu s left\n", reason, (unsigned long)left);
    }
    delay(1000);
  }
  return true;
}

int fillJson(const SensorData &reading, char *buf, size_t len) {
  return snprintf(
      buf, len,
      "{"
      "\"firmware\":\"enose-reference-1\","
      "\"data_source\":\"esp32\","
      "\"mode\":\"%s\","
      "\"batch_id\":\"%s\","
      "\"container\":%d,"
      "\"hour_index\":%d,"
      "\"logged_at\":\"%s\","
      "\"stable\":%s,"
      "\"mics_fault\":%s,"
      "\"sgp30_tvoc_ppb\":%.1f,"
      "\"sgp30_eco2_ppm\":%.1f,"
      "\"bme688_gas_ohm\":%.0f,"
      "\"bme688_temp_c\":%.2f,"
      "\"bme688_rh_pct\":%.1f,"
      "\"bme688_pressure_hpa\":%.1f,"
      "\"mq135_adc\":%d,"
      "\"mq3_adc\":%d,"
      "\"mics5524_adc\":%d,"
      "\"dht12_temp_c\":%.2f,"
      "\"dht12_rh_pct\":%.1f,"
      "\"dht12_valid\":%s,"
      "\"dht12_disagrees_with_bme\":%s,"
      "\"sgp30_tvoc_norm\":%.4f,"
      "\"sgp30_eco2_norm\":%.4f,"
      "\"bme688_gas_norm\":%.4f,"
      "\"mq135_norm\":%.4f,"
      "\"mq3_norm\":%.4f,"
      "\"mics5524_norm\":%.4f,"
      "\"mq3_over_mq135\":%.4f,"
      "\"bme_kOhm\":%.3f,"
      "\"sgp\":%.1f,"
      "\"mics\":%d,"
      "\"co2\":%.1f,"
      "\"temp\":%.2f,"
      "\"rh\":%.1f"
      "}",
      reading.mode,
      FIREBASE_BATCH_ID,
      reading.container,
      reading.hour_index,
      reading.logged_at,
      reading.stable ? "true" : "false",
      reading.mics_fault ? "true" : "false",
      reading.sgp30_tvoc_ppb,
      reading.sgp30_eco2_ppm,
      reading.bme688_gas_ohm,
      reading.bme688_temp_c,
      reading.bme688_rh_pct,
      reading.bme688_pressure_hpa,
      reading.mq135_adc,
      reading.mq3_adc,
      reading.mics5524_adc,
      reading.dht12_temp_c,
      reading.dht12_rh_pct,
      reading.dht_valid ? "true" : "false",
      reading.dht_disagrees_with_bme ? "true" : "false",
      reading.sgp30_tvoc_norm,
      reading.sgp30_eco2_norm,
      reading.bme688_gas_norm,
      reading.mq135_norm,
      reading.mq3_norm,
      reading.mics5524_norm,
      reading.mq3_over_mq135,
      reading.bme_kOhm,
      reading.sgp,
      reading.mics,
      reading.co2,
      reading.temp,
      reading.rh);
}

bool uploadReading(const SensorData &reading) {
  if (WiFi.status() != WL_CONNECTED && !connectWifi()) {
    Serial.println("Upload skipped: no Wi-Fi.");
    return false;
  }
  char body[2048];
  int written = fillJson(reading, body, sizeof(body));
  if (written <= 0 || written >= (int)sizeof(body)) {
    Serial.println("JSON did not fit in the buffer.");
    return false;
  }

  bool sheetsOk = false;
  if (strstr(SHEETS_URL, "REPLACE") == nullptr) {
    sheetsOk = postBody(SHEETS_URL, "POST", body, true, "Google Sheet");
  } else {
    Serial.println("Google Sheet skipped: set SHEETS_URL in secrets.h");
  }

  bool firebaseOk = false;
  if (strstr(FIREBASE_DATABASE_URL, "YOUR-PROJECT") == nullptr) {
    String live = String(FIREBASE_DATABASE_URL) + "/live/" + FIREBASE_BATCH_ID + ".json";
    String logUrl = String(FIREBASE_DATABASE_URL) + "/readings.json";
    if (strlen(FIREBASE_AUTH) > 0) {
      live += String("?auth=") + FIREBASE_AUTH;
      logUrl += String("?auth=") + FIREBASE_AUTH;
    }
    // PUT replaces the node the existing collection page is listening to.
    bool liveOk = postBody(live.c_str(), "PUT", body, false, "Firebase live");
    bool logOk = postBody(logUrl.c_str(), "POST", body, false, "Firebase log");
    firebaseOk = liveOk && logOk;
  } else {
    Serial.println("Firebase skipped: set FIREBASE_DATABASE_URL in secrets.h");
  }
  return sheetsOk || firebaseOk;
}

bool postBody(const char *url, const char *method, const char *body, bool followRedirect, const char *label) {
  WiFiClientSecure client;
  // Reference sketch: certificate checking is off so the board can post
  // without a certificate bundle. Pin a certificate before any deployment
  // you would trust with private data. See firmware/README.md.
  client.setInsecure();
  HTTPClient http;
  if (!http.begin(client, url)) {
    Serial.printf("%s: HTTP begin failed\n", label);
    return false;
  }
  http.setTimeout(8000);
  if (followRedirect) {
    http.setFollowRedirects(HTTPC_FORCE_FOLLOW_REDIRECTS);
  }
  http.addHeader("Content-Type", "application/json");
  int code;
  if (strcmp(method, "PUT") == 0) {
    code = http.PUT((uint8_t *)body, strlen(body));
  } else {
    code = http.POST((uint8_t *)body, strlen(body));
  }
  Serial.printf("%s HTTP %d\n", label, code);
  if (code > 0) {
    String response = http.getString();
    response.replace('\n', ' ');
    if (response.length() > 120) {
      response.remove(120);
    }
    Serial.printf("  body: %s\n", response.c_str());
  }
  http.end();
  return code >= 200 && code < 300;
}

void notifyPhone(const SensorData &reading) {
  if (strstr(NTFY_TOPIC, "REPLACE") != nullptr) {
    return;
  }
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }
  String url = String("https://ntfy.sh/") + NTFY_TOPIC;
  char message[240];
  snprintf(message, sizeof(message),
           "eNose %s container %d hour %d %s TVOC %.0f ppb eCO2 %.0f",
           reading.mode, reading.container, reading.hour_index,
           reading.stable ? "stable" : "UNSTABLE",
           reading.sgp30_tvoc_ppb, reading.sgp30_eco2_ppm);
  WiFiClientSecure client;
  client.setInsecure();
  HTTPClient http;
  if (!http.begin(client, url)) {
    return;
  }
  http.addHeader("Title", "eNose");
  http.addHeader("Content-Type", "text/plain");
  int code = http.POST((uint8_t *)message, strlen(message));
  Serial.printf("ntfy HTTP %d\n", code);
  http.end();
}

void printReading(const SensorData &reading) {
  Serial.println("---- reading ----");
  Serial.printf("mode %s  container %d  hour %d  %s\n",
                reading.mode, reading.container, reading.hour_index, reading.logged_at);
  Serial.printf("stable %s   MICS fault %s\n",
                reading.stable ? "yes" : "NO", reading.mics_fault ? "YES (reads ~0)" : "no");
  Serial.printf("SGP30  TVOC %.0f ppb   eCO2 %.0f ppm\n", reading.sgp30_tvoc_ppb, reading.sgp30_eco2_ppm);
  Serial.printf("BME688 %.1f C   %.0f %%RH   %.0f ohm gas   %.1f hPa\n",
                reading.bme688_temp_c, reading.bme688_rh_pct,
                reading.bme688_gas_ohm, reading.bme688_pressure_hpa);
  Serial.printf("MQ-135 %d   MQ-3 %d   MICS-5524 %d\n",
                reading.mq135_adc, reading.mq3_adc, reading.mics5524_adc);
  if (reading.dht_valid) {
    Serial.printf("DHT12 %.1f C  %.0f %%RH  %s\n",
                  reading.dht12_temp_c, reading.dht12_rh_pct,
                  reading.dht_disagrees_with_bme ? "DISAGREES with BME688 — ignore DHT12" : "close to BME688");
  } else {
    Serial.println("DHT12 no valid reading (optional; BME688 covers temperature and humidity).");
  }
  if (gHaveBaseline) {
    Serial.printf("baseline ratios  TVOC %.2f  gas %.2f  MQ3 %.2f  MQ135 %.2f\n",
                  reading.sgp30_tvoc_norm, reading.bme688_gas_norm,
                  reading.mq3_norm, reading.mq135_norm);
  }
  Serial.println("-----------------");
}

void formatTimestamp(char *out, size_t len) {
  struct tm info;
  if (!getLocalTime(&info, 0)) {
    strncpy(out, "unsynced", len - 1);
    out[len - 1] = '\0';
    return;
  }
  strftime(out, len, "%Y-%m-%d %H:%M:%S", &info);
}
