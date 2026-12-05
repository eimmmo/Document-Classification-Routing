import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def find_manual(path_arg):
    if path_arg:
        return Path(path_arg)
    for name in ("test_manual.csv", "manual_test.csv"):
        p = ROOT / "data" / name
        if p.exists():
            return p
    return ROOT / "data" / "test_manual.csv"


def collect_errors(pipe, path, split):
    df = pd.read_csv(path, encoding="utf-8").dropna(subset=["text", "label"]).reset_index(drop=True)
    proba = pipe.predict_proba(df["text"])
    pred = pipe.classes_[proba.argmax(axis=1)]
    out = pd.DataFrame({
        "split": split,
        "row": df.index,
        "true_label": df["label"],
        "predicted_label": pred,
        "confidence": proba.max(axis=1).round(4),
        "n_words": df["text"].str.split().str.len(),
        "text": df["text"],
    })
    return len(df), out[out["true_label"] != out["predicted_label"]]


def main(args):
    obj = joblib.load(args.model)
    pipe = obj["pipeline"]
    manual_path = find_manual(args.manual)

    parts, totals = [], {}
    for split, path in (("test", Path(args.test)), ("manual_test", manual_path)):
        if not path.exists():
            print(f"[warn] file not found: {path}")
            continue
        total, errors = collect_errors(pipe, path, split)
        totals[split] = total
        parts.append(errors)
        print(f"{split}: {len(errors)} misclassified out of {total}")

    errors = pd.concat(parts, ignore_index=True).sort_values(
        ["split", "confidence"], ascending=[True, False])

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    errors_csv = results_dir / "baseline_misclassified.csv"
    errors.to_csv(errors_csv, index=False, encoding="utf-8")

    pairs = (errors.groupby(["split", "true_label", "predicted_label"])
             .size().reset_index(name="count")
             .sort_values(["split", "count"], ascending=[True, False]))
    pairs_csv = results_dir / "baseline_confusion_pairs.csv"
    pairs.to_csv(pairs_csv, index=False, encoding="utf-8")

    print("\nMost common confusions (true -> predicted):")
    print(pairs.to_string(index=False))

    manual_errors = errors[errors["split"] == "manual_test"]
    if len(manual_errors):
        print("\nManual test errors (highest confidence first):")
        for _, r in manual_errors.iterrows():
            preview = " ".join(str(r["text"]).split()[:25])
            print(f"- true={r['true_label']} | predicted={r['predicted_label']} "
                  f"| conf={r['confidence']:.2f} | words={r['n_words']}\n  {preview}...")

    print(f"\nSaved to {errors_csv} and {pairs_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "baseline.joblib"))
    p.add_argument("--test", default=str(ROOT / "data" / "test.csv"))
    p.add_argument("--manual", default=None)
    main(p.parse_args())
