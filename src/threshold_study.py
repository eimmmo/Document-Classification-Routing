"""Study how the routing thresholds trade automation against errors.

For each evaluation set it reports, for several values of the auto-route
threshold: how many documents are routed automatically, how many of those are
wrong, and how many are left for a person.

Usage:
    python -m src.threshold_study --val data/val.csv --manual data/manual_test.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GRID = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]


def study(name, df, pipe):
    proba = pipe.predict_proba(df["text"])
    pred = [pipe.classes_[i] for i in proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    ok = [p == t for p, t in zip(pred, df["label"])]
    rows = []
    for t in GRID:
        auto = [c >= t for c in conf]
        n_auto = sum(auto)
        wrong_auto = sum(a and not o for a, o in zip(auto, ok))
        rows.append({
            "set": name,
            "auto_threshold": t,
            "auto_routed_%": round(100 * n_auto / len(df), 1),
            "wrong_in_auto": wrong_auto,
            "auto_accuracy_%": round(100 * (n_auto - wrong_auto) / n_auto, 1) if n_auto else None,
            "left_for_person_%": round(100 * (len(df) - n_auto) / len(df), 1),
        })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", required=True)
    p.add_argument("--manual", required=True)
    p.add_argument("--model", default=str(ROOT / "models" / "baseline.joblib"))
    p.add_argument("--out", default=str(ROOT / "results" / "threshold_study.csv"))
    args = p.parse_args()

    pipe = joblib.load(args.model)["pipeline"]
    parts = []
    for name, path in (("validation", args.val), ("manual", args.manual)):
        df = pd.read_csv(path, encoding="utf-8").dropna(subset=["text", "label"])
        parts.append(study(name, df, pipe))
    out = pd.concat(parts, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    print(f"\nsaved: {args.out}")


if __name__ == "__main__":
    main()