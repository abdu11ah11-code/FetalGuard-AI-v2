# FetalGuard AI v2 · web demo

A static research demo of the Phase 2 models. **Not a medical device.**

| Page | What it shows |
|---|---|
| Home | The three research questions and headline results |
| Try the model | The UCI LightGBM final model running in the browser on the 425 held-out records; edit any measurement and the reading updates; SHAP reasons for each record |
| Read a trace | Opens one of 14 real CTU-UHB recordings or a CSV file (columns FHR, optional UC and time), cleans it, marks events, applies the FIGO rules and ranks it against 552 births. Nothing is uploaded. Poor signals are not scored |
| Birth outcomes | All 552 CTU-UHB births ranked by the final ensemble (self-supervised CNN + Transformer + XGBoost), an alarm-threshold slider showing caught / missed / false alarms, FIGO guideline reading per birth |
| Results | Every model with its 95 % range on UCI, JNU-CTG and CTU-UHB, plus figures from `reports/v2/phase2/` |
| How it works | Pipeline, datasets and limitations in plain words |

No server is needed. The data comes from `public/data/`, written by

```
python scripts/v2/export_web_demo.py   # refits the UCI LightGBM with the step-1 parameters and checks it matches the saved predictions
python scripts/v2/export_trace_demo.py  # model and example recordings for "Read a trace" (needs the CTU-UHB download)
```

`src/ctg/` is a TypeScript port of the Python signal pipeline. `node tests/parity.mjs` checks that both give the same
feature values on the shipped recordings (`--all` for all 552). The recordings in `public/traces/` are unchanged files from the
CTU-UHB database (PhysioNet, Open Data Commons Attribution License 1.0).

## Run locally

```
cd web
npm install
npm run dev        # http://localhost:5173
npm run build      # static site in web/dist
```

## Free hosting

- **GitHub Pages** (set up): `.github/workflows/pages.yml` builds `web/` and deploys it on every push to `main` that touches `web/`.
  The site is at `https://abdu11ah11-code.github.io/FetalGuard-AI-v2/`.
- Any static host also works (Netlify, Vercel, Cloudflare Pages): build command `npm run build`, base directory `web`, publish directory `web/dist`.
