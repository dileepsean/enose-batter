/**
 * Google Sheet logger for the eNose reference firmware.
 *
 * The ESP32 cannot sign in to Google. Deploy this as a web app that anyone
 * with the link can call, and treat that link as a password. Put the /exec
 * URL in secrets.h. Do not commit the URL.
 *
 * Setup
 *   1. Create a Google Sheet. Note the ID in the sheet URL:
 *      https://docs.google.com/spreadsheets/d/<SPREADSHEET_ID>/edit
 *   2. Extensions → Apps Script. Replace the default file with this one.
 *   3. Paste the spreadsheet ID below.
 *   4. Deploy → New deployment → type Web app.
 *      Execute as: Me
 *      Who has access: Anyone
 *   5. Copy the URL that ends in /exec into SHEETS_URL.
 */

var SPREADSHEET_ID = "REPLACE_WITH_SPREADSHEET_ID";
var SHEET_NAME = "readings";

var COLUMNS = [
  "received_at",
  "logged_at",
  "firmware",
  "data_source",
  "mode",
  "batch_id",
  "container",
  "hour_index",
  "stable",
  "mics_fault",
  "sgp30_tvoc_ppb",
  "sgp30_eco2_ppm",
  "bme688_gas_ohm",
  "bme688_temp_c",
  "bme688_rh_pct",
  "bme688_pressure_hpa",
  "mq135_adc",
  "mq3_adc",
  "mics5524_adc",
  "dht12_temp_c",
  "dht12_rh_pct",
  "dht12_valid",
  "dht12_disagrees_with_bme",
  "sgp30_tvoc_norm",
  "sgp30_eco2_norm",
  "bme688_gas_norm",
  "mq135_norm",
  "mq3_norm",
  "mics5524_norm",
  "mq3_over_mq135",
  "bme_kOhm",
  "sgp",
  "mics",
  "co2",
  "temp",
  "rh"
];

function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(15000);
  try {
    var body = JSON.parse(e.postData.contents);
    var sheet = SpreadsheetApp.openById(SPREADSHEET_ID).getSheetByName(SHEET_NAME);
    if (!sheet) {
      sheet = SpreadsheetApp.openById(SPREADSHEET_ID).insertSheet(SHEET_NAME);
    }
    if (sheet.getLastRow() === 0) {
      sheet.appendRow(COLUMNS);
    }
    var row = COLUMNS.map(function (key) {
      if (key === "received_at") {
        return new Date();
      }
      var value = body[key];
      return value === undefined || value === null ? "" : value;
    });
    sheet.appendRow(row);
    return ContentService
      .createTextOutput(JSON.stringify({ ok: true }))
      .setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService
      .createTextOutput(JSON.stringify({ ok: false, error: String(err) }))
      .setMimeType(ContentService.MimeType.JSON);
  } finally {
    lock.releaseLock();
  }
}
