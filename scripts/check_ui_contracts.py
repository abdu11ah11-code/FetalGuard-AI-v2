"""Check preview data offline. Add --live http://127.0.0.1:8000 for GET-only parity checks."""

import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
KEYS = ("LB AC FM UC DL DS DP ASTV MSTV ALTV MLTV Width Min Max Nmax "
        "Nzeros Mode Mean Median Variance Tendency").split()
CLASSES = ["Normal", "Suspect", "Pathological"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def metadata(meta):
    check(meta["classes"] == CLASSES, "class order")
    check([f["key"] for f in meta["features"]] == KEYS, "feature order")
    return [(f["key"], f["unit"]) for f in meta["features"]]


def preview():
    data = json.loads((FRONTEND / "demo/demo-data.json").read_text(encoding="utf8"))
    metadata(data["meta"])
    predictions = data["predictions"]
    samples = data["samples"]
    check(len(samples) == len(predictions) == 423, "held-out count")
    check({s["record_id"] for s in samples} == set(predictions), "sample identity")
    check({s["label"] for s in samples} == set(CLASSES), "sample classes")
    for i, sample in enumerate(samples, 1):
        p = predictions[sample["record_id"]]
        x = p["features"]
        at = f"sample {i} "
        check(set(x) == set(KEYS) and all(map(math.isfinite, x.values())), at + "features")
        check(sample["label"] == p["reference_label"], at + "reference")
        check(all(sample[k] == x[k] for k in ("LB", "ASTV", "ALTV", "AC", "DP")), at + "summary")
        probs = p["probabilities"]
        check(set(probs) == set(CLASSES) and all(0 <= v <= 1 for v in probs.values())
              and abs(sum(probs.values()) - 1) < 1e-5, at + "probabilities")
        check(max(probs, key=probs.get) == p["predicted_class"], at + "prediction")
        check(p["review_priority"] in ("Routine", "Review", "Urgent review"), at + "priority")
        explanation = p["explanation"]
        check(explanation["explained_class"] == p["predicted_class"], at + "explained class")
        rows = explanation["contributions"]
        check(Counter(r["feature"] for r in rows) == Counter(KEYS), at + "SHAP coverage")
        check(all(r["value"] == x[r["feature"]] and set(r["shap"]) == set(CLASSES)
                  for r in rows), at + "SHAP alignment")

    public = (FRONTEND / "public/sample_batch.csv").read_text(encoding="utf-8-sig")
    for source in (public, data["sampleBatchCsv"]):
        batch = list(csv.DictReader(io.StringIO(source)))
        check(batch, "empty sample batch")
        for i, row in enumerate(batch, 1):
            p = predictions[row["record_id"]]
            check(all(float(row[k]) == p["features"][k] for k in KEYS), f"batch row {i}")
    print("PASS preview samples, predictions, explanations and batch files")
    return data


def live(base, data):
    def get(path):
        with urlopen(base.rstrip("/") + "/api/" + path, timeout=15) as response:
            body = response.read().decode("utf-8-sig")
        return body if ".csv?" in path else json.loads(body)

    check(metadata(get("meta")) == metadata(data["meta"]), "live units")
    for label in CLASSES:
        page = get(f"samples?cls={label}&limit=1")
        expected = [s for s in data["samples"] if s["label"] == label]
        check(page["total"] == len(expected) and len(page["items"]) == 1, "sample filter")
        row = page["items"][0]
        check(row in expected, "live sample summary")
        key = row["record_id"]
        detail = get("samples/" + quote(key, safe=""))
        check(detail["record_id"] == key and detail["reference_label"] == label
              and detail["features"] == data["predictions"][key]["features"], "live sample detail")
    print("PASS live metadata and class-filtered samples")

    total = get("overview")["assessments"]["flagged"]
    fields = ("record_id", "created_at", "predicted_class", "review_priority")
    expected = Counter()
    seen = set()
    while True:
        page = get(f"assessments?flagged=true&limit=50&offset={len(seen)}")
        check(page["total"] == total, "flagged total changed")
        for row in page["items"]:
            check(row["id"] not in seen and row["predicted_class"] in CLASSES[1:], "flagged page")
            seen.add(row["id"])
            expected[tuple(row[k] for k in fields)] += 1
        if len(seen) == total:
            break
        check(page["items"] and len(seen) < total, "flagged pagination")
    export = csv.DictReader(io.StringIO(get("assessments/export.csv?flagged=true")))
    check(export.fieldnames and export.fieldnames[-len(KEYS):] == KEYS
          and set(fields) <= set(export.fieldnames), "export headers")
    check(Counter(tuple(row[k] for k in fields) for row in export) == expected, "flagged export")
    print(f"PASS flagged overview, history and CSV ({total} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", metavar="BASE_URL")
    args = parser.parse_args()
    demo = preview()
    if args.live:
        live(args.live, demo)
