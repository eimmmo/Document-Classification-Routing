import argparse
import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.evaluate import (
    compute_metrics,
    format_report,
    save_confusion_matrix,
    save_metrics,
)
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "baseline.joblib"
REPORTS_DIR = ROOT / "reports"
RESULTS_DIR = ROOT / "results"
EXPERIMENT_NAME = "doc-router"
SEED = 42


def load_split(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df.dropna(subset=["text", "label"])
    return df[["text", "label"]]


def make_demo_data(n_per_class: int = 60, seed: int = SEED):
    rng = np.random.default_rng(seed)
    vocab = {
        "Complaint": "refund charged unauthorized dispute fraud bank account fee billing error "
                     "complaint unfair customer service denied".split(),
        "Contract": "agreement party shall governing law termination clause liability indemnify "
                    "warranty term effective confidential".split(),
        "Service Request": "laptop password reset access ticket install software vpn printer "
                           "network request help support".split(),
    }
    common = "the please with this that was for our your have been regarding".split()

    def doc(words):
        n = int(rng.integers(20, 40))
        pool = list(words) * 3 + common
        return " ".join(rng.choice(pool, size=n))

    rows = [(doc(w), lab) for lab, w in vocab.items() for _ in range(n_per_class)]
    df = pd.DataFrame(rows, columns=["text", "label"]).sample(frac=1, random_state=seed)
    n = len(df)
    a, b = int(n * 0.7), int(n * 0.85)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def build_pipeline(features="tfidf", clf="lr", ngram_max=2, class_weight=None,
                   max_features=None, min_df=2) -> Pipeline:
    vec_cls = TfidfVectorizer if features == "tfidf" else CountVectorizer
    vec = vec_cls(
        preprocessor=clean_text,
        token_pattern=r"\S+",
        lowercase=False,
        ngram_range=(1, ngram_max),
        min_df=min_df,
        max_features=max_features,
    )
    if clf == "nb":
        model = MultinomialNB()
    else:
        model = LogisticRegression(max_iter=1000, class_weight=class_weight,
                                   random_state=SEED)
    return Pipeline([("vec", vec), ("clf", model)])


def top_words(pipe: Pipeline, k: int = 15) -> dict:
    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    scores = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    classes = list(clf.classes_)
    if scores.shape[0] == 1 and len(classes) == 2:
        scores = np.vstack([-scores[0], scores[0]])
    return {c: names[np.argsort(scores[i])[::-1][:k]].tolist()
            for i, c in enumerate(classes)}


def _mlflow():
    try:
        import mlflow
        return mlflow
    except ImportError:
        print("[warn] mlflow is not installed, experiment tracking is skipped.")
        return None


def validation_row(name, features, clf, args, m, labels, selected=False) -> dict:
    row = {
        "experiment": name,
        "features": features,
        "classifier": clf,
        "ngram_max": args.ngram_max,
        "class_weight": args.class_weight,
        "min_df": args.min_df,
        "max_features": args.max_features,
        "accuracy": round(m["accuracy"], 4),
        "macro_precision": round(m["macro_precision"], 4),
        "macro_recall": round(m["macro_recall"], 4),
        "macro_f1": round(m["macro_f1"], 4),
        "weighted_precision": round(m["weighted_precision"], 4),
        "weighted_recall": round(m["weighted_recall"], 4),
        "weighted_f1": round(m["weighted_f1"], 4),
    }
    for lab in labels:
        row[f"f1_{lab}"] = round(m["per_class"][lab]["f1"], 4)
    row["selected"] = selected
    return row


def main(args):
    if args.demo:
        print("[demo] Synthetic data: these numbers are not valid for the report.")
        train, val, test = make_demo_data()
    else:
        train = load_split(DATA_DIR / "train.csv")
        val = load_split(DATA_DIR / "val.csv")
        test = load_split(DATA_DIR / "test.csv")

    labels = sorted(train["label"].unique())
    print(f"train={len(train)} val={len(val)} test={len(test)} labels={labels}")

    grid = list(itertools.product(args.features, args.classifiers))
    mlflow = _mlflow()
    if mlflow:
        mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    for features, clf in grid:
        name = f"{features}+{clf}"
        pipe = build_pipeline(features, clf, args.ngram_max, args.class_weight,
                              args.max_features, args.min_df)
        pipe.fit(train["text"], train["label"])
        m = compute_metrics(val["label"], pipe.predict(val["text"]), labels)
        print(f"\n== {name} (validation) ==\n{format_report(m)}")
        results.append((m["macro_f1"], name, features, clf, pipe, m))

        if mlflow:
            with mlflow.start_run(run_name=f"baseline-{name}"):
                mlflow.log_params({
                    "features": features, "classifier": clf,
                    "ngram_max": args.ngram_max, "class_weight": args.class_weight,
                    "max_features": args.max_features, "min_df": args.min_df,
                    "demo": args.demo,
                })
                mlflow.log_metrics({k: v for k, v in m.items()
                                    if isinstance(v, float)})

    results.sort(key=lambda r: r[0], reverse=True)
    best_f1, best_name, _, _, best_pipe, _ = results[0]
    print(f"\n>>> Best on validation: {best_name} (macro F1={best_f1:.4f})")

    tag = "demo_" if args.demo else ""
    rows = [validation_row(name, f, c, args, m, labels, selected=(name == best_name))
            for _, name, f, c, _, m in results]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val_csv = RESULTS_DIR / f"{tag}baseline_validation_results.csv"
    pd.DataFrame(rows).to_csv(val_csv, index=False, encoding="utf-8")
    print(f"Validation results saved to {val_csv}")

    test_m = compute_metrics(test["label"], best_pipe.predict(test["text"]), labels)
    print(f"\n== {best_name} (TEST, evaluated once) ==\n{format_report(test_m)}")

    save_metrics(test_m, REPORTS_DIR / f"{tag}baseline_test_metrics.json")
    save_confusion_matrix(test_m, REPORTS_DIR / f"{tag}baseline_confusion_matrix.png")
    words = top_words(best_pipe)
    for c, w in words.items():
        print(f"top words [{c}]: {', '.join(w)}")

    out = Path(args.model_out) if args.model_out else (
        MODEL_PATH.with_name("baseline_demo.joblib") if args.demo else MODEL_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best_pipe, "labels": labels, "name": best_name}, out)
    print(f"\nModel saved to {out}")

    if mlflow:
        with mlflow.start_run(run_name=f"baseline-best-{best_name}"):
            mlflow.log_params({"selected": best_name, "demo": args.demo})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()
                                if isinstance(v, float)})
            mlflow.log_artifact(str(REPORTS_DIR / f"{tag}baseline_confusion_matrix.png"))
            mlflow.log_artifact(str(val_csv))
            mlflow.log_artifact(str(out))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="run on synthetic data")
    p.add_argument("--features", nargs="+", default=["tfidf", "bow"],
                   choices=["tfidf", "bow"])
    p.add_argument("--classifiers", nargs="+", default=["nb", "lr"], choices=["nb", "lr"])
    p.add_argument("--ngram-max", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--class-weight", default=None, choices=[None, "balanced"])
    p.add_argument("--max-features", type=int, default=None)
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--model-out", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
