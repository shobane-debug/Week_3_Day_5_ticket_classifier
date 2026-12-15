"""Build reports/model_comparison.md from baseline + DistilBERT metrics (validation set).

Usage: python src/compare_models.py
"""
import json
import os

base = json.load(open("reports/baseline_metrics.json"))
bert = json.load(open("reports/distilbert_metrics.json")) if os.path.exists("reports/distilbert_metrics.json") else None
rows = ["| Label | Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Training time | Inference / ticket |",
        "|---|---|---|---|---|---|---|---|"]
for label in ["category", "priority"]:
    for name, key in [("TF-IDF (word) + LogReg", "word"), ("TF-IDF (word+char) + LogReg", "word+char")]:
        m = base[label][key]
        rows.append(f"| {label} | {name} | {m['val']['accuracy']:.3f} | {m['val']['macro_f1']:.3f} | "
                    f"{m['test']['accuracy']:.3f} | {m['test']['macro_f1']:.3f} | {m['train_seconds']:.1f} s (incl. grid search) | "
                    f"{m['val']['inference_ms_per_ticket']:.2f} ms |")
    if bert and label in bert:
        m = bert[label]
        rows.append(f"| {label} | DistilBERT (fine-tuned, {m['device']}) | {m['val']['accuracy']:.3f} | {m['val']['macro_f1']:.3f} | "
                    f"{m['test']['accuracy']:.3f} | {m['test']['macro_f1']:.3f} | {m['train_seconds']:.0f} s | "
                    f"{m['inference_ms_per_ticket']:.1f} ms |")
    else:
        rows.append(f"| {label} | DistilBERT | _run `python src/train_distilbert.py`_ | | | | | |")
open("reports/model_comparison.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
