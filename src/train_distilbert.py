"""Fine-tune DistilBERT with the Hugging Face Trainer API for category and priority.

Needs: pip install -r requirements-ml.txt   (GPU strongly recommended, e.g. free Colab T4)
Usage: python src/train_distilbert.py --labels category priority --epochs 4

Outputs:
  models/distilbert_<label>/            (model + tokenizer, loaded by the API)
  reports/distilbert_metrics.json       (val/test accuracy, macro F1, train time, inference ms/ticket)
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

BASE = "distilbert-base-uncased"
SEED = 42


class TicketDS(Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok(list(texts), truncation=True, max_length=128, padding=False)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def metrics_fn(p):
    preds = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, preds),
            "macro_f1": f1_score(p.label_ids, preds, average="macro")}


def time_inference(model, tok, texts, device):
    """Average latency per ticket, one ticket at a time (real API usage)."""
    model.eval()
    sample = list(texts[:100])
    with torch.no_grad():
        for t in sample[:5]:  # warm-up
            model(**tok(t, return_tensors="pt", truncation=True, max_length=128).to(device))
        t0 = time.perf_counter()
        for t in sample:
            model(**tok(t, return_tensors="pt", truncation=True, max_length=128).to(device))
    return (time.perf_counter() - t0) / len(sample) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", default=["category", "priority"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, test = (pd.read_csv(f"data/processed/{s}.csv") for s in ["train", "val", "test"])
    tok = AutoTokenizer.from_pretrained(BASE)
    results = {}
    for label in a.labels:
        classes = sorted(train[label].unique())
        l2i = {c: i for i, c in enumerate(classes)}
        mk = lambda df: TicketDS(df["text"], df[label].map(l2i), tok)
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE, num_labels=len(classes), id2label=dict(enumerate(classes)), label2id=l2i)
        args = TrainingArguments(
            output_dir=f"models/_runs/{label}", num_train_epochs=a.epochs, learning_rate=a.lr,
            per_device_train_batch_size=a.batch, per_device_eval_batch_size=64,
            eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
            metric_for_best_model="macro_f1", save_total_limit=1, weight_decay=0.01,
            warmup_ratio=0.1, report_to="none", seed=SEED, fp16=torch.cuda.is_available())
        trainer = Trainer(model=model, args=args, train_dataset=mk(train), eval_dataset=mk(val),
                          tokenizer=tok, compute_metrics=metrics_fn)
        t0 = time.perf_counter()
        trainer.train()
        train_s = time.perf_counter() - t0
        v = trainer.evaluate(mk(val))
        t = trainer.evaluate(mk(test), metric_key_prefix="test")
        results[label] = {
            "val": {"accuracy": round(v["eval_accuracy"], 4), "macro_f1": round(v["eval_macro_f1"], 4)},
            "test": {"accuracy": round(t["test_accuracy"], 4), "macro_f1": round(t["test_macro_f1"], 4)},
            "train_seconds": round(train_s, 1), "device": device,
            "inference_ms_per_ticket": round(time_inference(trainer.model, tok, val["text"].tolist(), device), 2),
        }
        trainer.save_model(f"models/distilbert_{label}")
        tok.save_pretrained(f"models/distilbert_{label}")
        print(label, results[label])
    json.dump(results, open("reports/distilbert_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
