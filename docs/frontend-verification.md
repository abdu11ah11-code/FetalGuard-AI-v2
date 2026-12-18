# Frontend redesign verification

The older FastAPI build opened Overview at the root. Rebuilding the frontend served the 3D landing page at / and kept Overview at /overview. Reload once if a browser retained the old app.

## Run locally

With dependencies installed, run the following in PowerShell from the repository root.

```powershell
Set-Location frontend
npm.cmd run lint
npm.cmd run build:demo
npm.cmd run build
Set-Location ..
.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```

Open http://127.0.0.1:8000/. The standalone preview is frontend/dist-demo/index.html. It uses in-memory navigation and precomputed predictions. The live server supports direct URLs, new feature values and reports.

## Checks performed

Measured document scroll width against client width after each main heading appeared at 360, 390, 768, 1024, 1440 and 1920 CSS pixels. All 48 checks passed. Individual chart and table regions may scroll internally. Browser inspection used an isolated SQLite database with public sample records.

| View | Browser evidence |
| --- | --- |
| / | Folded CTG paper, annotation switching, public CTG-0636 example in live and static builds |
| /overview | Desktop queue with six urgent and six review priorities alongside eleven flagged predictions |
| /assess | Sample selection, saved prediction, empty manual form reports 21 issues |
| /results | Saved record, three probabilities, separate priority, link to the same explanation |
| /history | Narrow-screen records, cancellation, confirmation, focus recovery and count 41 to 40 |
| /analytics | Measurement selector, distributions and class sizes |
| /lab | Selection summary, holdout metrics and section navigation |
| /explain | Saved assessment selector, reference label and target class |

The API returned a printable report, accepted the 40-row CSV, rejected malformed CSV and left history unchanged for an unsaved prediction. The read-only contract script checked all 423 preview samples and live flagged CSV parity.

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/check_ui_contracts.py --live http://127.0.0.1:8000
```

The public main branch passed all 39 Python tests and Ruff checks. The development checkout used for browser testing passed its separate 81-test suite with eight warnings. Both frontend builds and lint passed. Live entry JavaScript changed from the previous 829 kB single bundle to about 281 kB plus lazy chunks. The WebGL renderer is 532 kB before compression and triggers the Vite size warning. The single-file preview is about 3.5 MB.

## Coverage limits

Screenshots were reviewed in the browser without saving an image archive. Layout checks do not establish full accessibility compliance. Print layout, screen readers, 200% zoom, real-device frame rate, WebGL context loss, reduced-motion emulation, memory and Core Web Vitals still need dedicated verification. No field performance claims are made.
