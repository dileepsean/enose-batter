# Firebase and sheet security

The two collection pages (`eNose_v4_final.html` and `eNose_Firebase_GUI.html`) already contain a Firebase web configuration for the project **enose-batter**. A web `apiKey` is not a private password. Anyone can read it from the page. What it is allowed to do is set in the Google Cloud and Firebase consoles. Do those steps before treating the database as anything other than a public lab log.

The pages were not changed, so they still initialise Firebase the same way and still write without a signed-in user. The rules below keep that behaviour and close every other path.

## 1. Restrict the browser key by website

1. Open [Firebase console](https://console.firebase.google.com/) and select **enose-batter**.
2. Project settings (gear) → General → Your apps → the web app. Confirm the `apiKey` matches the value in `eNose_v4_final.html`.
3. Open [Google Cloud credentials](https://console.cloud.google.com/apis/credentials) for the same project.
4. Click the browser key whose value is that `apiKey`.
5. Application restrictions → **HTTP referrers**.
6. Add these referrers and save:
   - `https://dileepsean.github.io/*`
   - `http://localhost/*`
   - `http://127.0.0.1/*`
7. Reload both collection pages. The corner indicator should still say the database is connected. If it stays offline, the referrer list is missing the site you opened.

Referrer restriction stops other websites from using this key. It does not stop a person who calls the database URL directly. The rules in the next section are what limit those calls.

Leave API restrictions unset until the pages connect. After that, you can restrict the key to the Firebase APIs the pages actually call, then reload again. If the indicator goes offline, undo the API restriction.

## 2. Realtime Database rules

Firebase console → Build → Realtime Database → **Rules**.

The collection pages read and write only these paths:

- `live/<batch id>` — live sensor object. The reference firmware also writes here.
- `sessions/<session id>` — a saved collection session, including delete.
- `ml_results/<id>` — the prediction page stores its on-screen model card here.

Replace an open `".read": true, ".write": true` root with:

```json
{
  "rules": {
    ".read": false,
    ".write": false,
    "live": {
      "$batchId": {
        ".read": true,
        ".write": true
      }
    },
    "sessions": {
      "$sessionId": {
        ".read": true,
        ".write": true
      }
    },
    "ml_results": {
      "$id": {
        ".read": true,
        ".write": true
      }
    },
    "readings": {
      "$id": {
        ".read": false,
        ".write": true
      }
    }
  }
}
```

`readings` is the log the reference firmware appends. The collection pages do not need to read it.

Publish the rules, then on both pages run a short **test** collection (the pages mark test mode as not saved) and one real sync only if you are willing to write a row. Confirm the corner still says connected and that a session sync still succeeds.

These rules still allow anyone who knows the database URL to write those four paths, because the pages do not sign users in. Turning on `auth != null` now would stop the pages from saving. Sign-in can be added later; until that code exists, leave the four paths open and keep every other path closed.

## 3. Firmware secret

`firmware/enose_esp32/secrets.h` is gitignored. The database URL can be copied from the pages. A database secret, the Google Sheet web-app URL, Wi-Fi passwords, and the ntfy topic stay in that file and out of git.

The reference sketch calls `setInsecure()` on its HTTPS client. That skips certificate checks so a lab board can post without a certificate bundle. It is a reasonable classroom setting on your own phone hotspot. It is not the setting to use if the link will carry private data.

## 4. Google Sheet

The Apps Script in `firmware/apps_script/Code.gs` has to be deployed as "Anyone" because the ESP32 cannot log in to Google. The `/exec` URL is a password. If it leaks, deploy a new version and update `SHEETS_URL`. The spreadsheet ID inside the script is not a problem by itself; the deployment URL is.

## 5. What not to do

- Do not rotate the web `apiKey` and expect the database to become private. Update the rules.
- Do not paste `secrets.h`, a database secret, or the Apps Script `/exec` URL into a commit, a slide, or a chat log.
