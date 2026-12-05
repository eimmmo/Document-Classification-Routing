import argparse
import statistics
import time
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import compute_metrics, save_metrics

ROOT = Path(__file__).resolve().parent.parent


def _find_manual(path_arg):
    if path_arg:
        return Path(path_arg)
    for name in ("test_manual.csv", "manual_test.csv"):
        p = ROOT / "data" / name
        if p.exists():
            return p
    return ROOT / "data" / "test_manual.csv"


def eval_file(pipe, labels, path):
    df = pd.read_csv(path, encoding="utf-8").dropna(subset=["text", "label"])
    m = compute_metrics(df["label"], pipe.predict(df["text"]), labels)
    return {"n": len(df), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"]}


def inference_time_ms(pipe, texts, n=200):
    texts = list(texts)[:n]
    for t in texts[:5]:
        pipe.predict_proba([t])
    times = []
    for t in texts:
        s = time.perf_counter()
        pipe.predict_proba([t])
        times.append((time.perf_counter() - s) * 1000)
    return {"median_ms": statistics.median(times),
            "mean_ms": statistics.mean(times), "n_texts": len(times)}


def main(args):
    model_path = Path(args.model)
    obj = joblib.load(model_path)
    pipe, labels = obj["pipeline"], obj["labels"]
    test_path, manual_path = Path(args.test), _find_manual(args.manual)

    result = {"model": obj.get("name"), "model_file": model_path.name,
              "model_size_mb": round(model_path.stat().st_size / 1024 / 1024, 3)}
    result["test"] = eval_file(pipe, labels, test_path)
    if manual_path.exists():
        result["manual_test"] = eval_file(pipe, labels, manual_path)
    else:
        print(f"[warn] manual test file not found: {manual_path}")
    test_df = pd.read_csv(test_path, encoding="utf-8").dropna(subset=["text"])
    result["inference"] = inference_time_ms(pipe, test_df["text"])

    out = ROOT / "reports" / "baseline_benchmark.json"
    save_metrics(result, out)

    rows = [{"split": k, "n": result[k]["n"], "accuracy": round(result[k]["accuracy"], 4),
             "macro_f1": round(result[k]["macro_f1"], 4)}
            for k in ("test", "manual_test") if k in result]
    summary = pd.DataFrame(rows)
    summary["model"] = result["model"]
    summary["model_size_mb"] = result["model_size_mb"]
    summary["inference_median_ms"] = round(result["inference"]["median_ms"], 3)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = results_dir / "baseline_benchmark.csv"
    summary.to_csv(summary_csv, index=False, encoding="utf-8")

    print("\n=========== Baseline numbers ===========")
    print(f"Model            : {result['model']}")
    for k in ("test", "manual_test"):
        if k in result:
            r = result[k]
            print(f"{k:<16} : accuracy={r['accuracy']:.4f}  macro F1={r['macro_f1']:.4f}  (n={r['n']})")
    print(f"Model size       : {result['model_size_mb']} MB")
    print(f"Inference time   : {result['inference']['median_ms']:.2f} ms per text (median)")
    print(f"\nSaved to {out} and {summary_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "baseline.joblib"))
    p.add_argument("--test", default=str(ROOT / "data" / "test.csv"))
    p.add_argument("--manual", default=None)
    main(p.parse_args())
