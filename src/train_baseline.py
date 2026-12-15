"""TF-IDF + Logistic Regression baselines for category and priority.

- Tunes ngram_range and C with 5-fold CV (GridSearchCV, macro F1)
- Reports accuracy / macro F1 on validation (and test), saves confusion matrices
- Lists the 10 most confusing validation tickets per label (wrong + highest confidence)
- Bonus: word+char n-gram TF-IDF (FeatureUnion) compared with word-only
- Saves joblib models to models/ and metrics to reports/baseline_metrics.json

Usage: python src/train_baseline.py
"""
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion

SEED = 42
LABELS = ["category", "priority"]
train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/val.csv")
test = pd.read_csv("data/processed/test.csv")

WORD_GRID = {"tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)], "clf__C": [0.1, 1, 10, 100]}


def word_pipe():
    return Pipeline([("tfidf", TfidfVectorizer(sublinear_tf=True, min_df=1)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])


def char_pipe():
    feats = FeatureUnion([
        ("word", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))),
        ("char", TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(2, 5))),
    ])
    return Pipeline([("tfidf", feats), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])


CHAR_GRID = {"clf__C": [1, 10, 100]}


def evaluate(model, df, label):
    t0 = time.perf_counter()
    pred = model.predict(df["text"])
    per_ticket_ms = (time.perf_counter() - t0) / len(df) * 1000
    return pred, {"accuracy": round(accuracy_score(df[label], pred), 4),
                  "macro_f1": round(f1_score(df[label], pred, average="macro"), 4),
                  "inference_ms_per_ticket": round(per_ticket_ms, 3)}


def plot_cm(model, df, pred, label, tag):
    classes = list(model.classes_)
    cm = confusion_matrix(df[label], pred, labels=classes)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{tag}: {label} (validation)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(f"reports/confusion_{label}_{tag}.png", dpi=130)
    plt.close(fig)


def confusing(model, df, label, k=10):
    proba = model.predict_proba(df["text"])
    classes = list(model.classes_)
    pred = np.array(classes)[proba.argmax(1)]
    wrong = pred != df[label].values
    out = df[wrong].copy()
    out["predicted"] = pred[wrong]
    out["confidence"] = proba.max(1)[wrong].round(3)
    return out.sort_values("confidence", ascending=False).head(k)[
        ["text", label, "predicted", "confidence"]]


WHY = {
    "category": ("**Why (guesses):** (1) Most confident errors are *multi-issue tickets* (\"... also ...\"): "
                 "the bag-of-words model sees words from two categories and the second clause often wins. "
                 "(2) *General* feedback/suggestion tickets share generic words (\"feature\", \"plan\") "
                 "with Technical/Shipping. (3) Typos (\"shwos\", \"arirves\") produce unseen tokens, so key evidence is lost; "
                 "word n-grams cannot recover them."),
    "priority": ("**Why (guesses):** (1) Priority depends mostly on a short urgency phrase, and ~20% of tickets in this "
                 "dataset have an urgency phrase that disagrees with the label (label noise), so some errors are not fixable. "
                 "(2) Tickets with *no* urgency phrase fall back to category priors. (3) \"Medium\" phrases "
                 "(\"quite annoying\", \"tried twice\") overlap semantically with Low/High, and TF-IDF cannot judge intensity."),
}


def main():
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, errors_md = {}, ["# Error analysis: 10 most confusing validation tickets", "",
                              "Ranked by model confidence among wrong predictions (confident mistakes).", ""]
    for label in LABELS:
        results[label] = {}
        for name, pipe, grid in [("word", word_pipe(), WORD_GRID), ("word+char", char_pipe(), CHAR_GRID)]:
            t0 = time.perf_counter()
            gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
            gs.fit(train["text"], train[label])
            train_s = time.perf_counter() - t0
            best = gs.best_estimator_
            pred, vm = evaluate(best, val, label)
            _, tm = evaluate(best, test, label)
            results[label][name] = {"best_params": {k: str(v) for k, v in gs.best_params_.items()},
                                    "cv_macro_f1": round(gs.best_score_, 4),
                                    "val": vm, "test": tm, "train_seconds": round(train_s, 2)}
            plot_cm(best, val, pred, label, name.replace("+", "_"))
            print(f"[{label}/{name}] CV F1={gs.best_score_:.3f} val acc={vm['accuracy']} "
                  f"macroF1={vm['macro_f1']} params={gs.best_params_}")
            if name == "word":  # the official baseline that gets deployed/compared
                joblib.dump(best, f"models/baseline_{label}.joblib")
                errs = confusing(best, val, label)
                errors_md += [f"## {label.capitalize()}", "", "| # | Text | True | Predicted | Conf. |",
                              "|---|---|---|---|---|"]
                for i, r in enumerate(errs.itertuples(index=False), 1):
                    errors_md.append(f"| {i} | {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
                errors_md += ["", WHY[label], ""]
    json.dump(results, open("reports/baseline_metrics.json", "w"), indent=2)
    open("reports/error_analysis.md", "w").write("\n".join(errors_md) + "\n")


if __name__ == "__main__":
    main()
