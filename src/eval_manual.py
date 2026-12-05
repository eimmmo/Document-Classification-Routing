"""Evaluate a saved model on the hand-written manual test set.

Usage:
    python -m src.eval_manual --csv data/manual_test.csv
    python -m src.eval_manual --csv data/manual_test.csv --model models/baseline.joblib
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import compute_metrics, format_report, save_confusion_matrix, save_metrics
from src.routing import route

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(ROOT / "data" / "manual_test.csv"))
    p.add_argument("--model", default=str(ROOT / "models" / "baseline.joblib"))
    p.add_argument("--out-dir", default=str(ROOT / "reports"))
    args = p.parse_args()

    df = pd.read_csv(args.csv, encoding="utf-8").dropna(subset=["text", "label"])
    pipe = joblib.load(args.model)["pipeline"]
    labels = sorted(pipe.classes_)

    proba = pipe.predict_proba(df["text"])
    df["predicted"] = [pipe.classes_[i] for i in proba.argmax(axis=1)]
    df["confidence"] = proba.max(axis=1).round(4)
    df["action"] = [route(l, c)["action"] for l, c in zip(df["predicted"], df["confidence"])]
    df["n_words"] = df["text"].str.split().str.len()

    m = compute_metrics(df["label"], df["predicted"], labels)
    print(f"model: {args.model}\nrows: {len(df)}\n")
    print(format_report(m))
    print("\nlabels:", m["labels"])
    for lab, row in zip(m["labels"], m["confusion_matrix"]):
        print(f"{lab:<16}", row)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_metrics(m, out / "manual_test_metrics.json")
    save_confusion_matrix(m, out / "manual_test_confusion_matrix.png")
    wrong = df[df["label"] != df["predicted"]]
    wrong[["label", "predicted", "confidence", "action", "n_words", "text"]].to_csv(
        out / "manual_test_errors.csv", index=False, encoding="utf-8")
    print(f"\nwrong: {len(wrong)}/{len(df)}  -> {out / 'manual_test_errors.csv'}")
    print(wrong[["label", "predicted", "confidence", "n_words"]].to_string(index=False))


if __name__ == "__main__":
    main()