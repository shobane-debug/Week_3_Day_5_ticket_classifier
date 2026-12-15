"""FastAPI service for the support-ticket classifier.

Backend is chosen with MODEL_BACKEND (default: baseline).
  baseline   -> models/baseline_{category,priority}.joblib  (TF-IDF + LogReg)
  distilbert -> models/distilbert_{category,priority}/       (needs torch + transformers)
Models are loaded ONCE at startup (lifespan) and stored on app.state.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MAX_BATCH = 100


class TicketIn(BaseModel):
    text: str = Field(..., max_length=5000, examples=["I was charged twice"])

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty")
        return v


class Prediction(BaseModel):
    category: str
    priority: str
    confidence: float = Field(..., description="Conservative overall confidence = min(category, priority)")
    category_confidence: float
    priority_confidence: float


class BatchIn(BaseModel):
    tickets: List[TicketIn] = Field(..., min_length=1, max_length=MAX_BATCH)


class BatchOut(BaseModel):
    count: int
    predictions: List[Prediction]


class BaselineBackend:
    name = "baseline"

    def __init__(self):
        self.models = {l: joblib.load(MODELS / f"baseline_{l}.joblib") for l in ("category", "priority")}

    def predict_proba(self, texts, label):
        m = self.models[label]
        proba = m.predict_proba(texts)
        return list(m.classes_), proba


class DistilBertBackend:
    name = "distilbert"

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok, self.models = {}, {}
        for l in ("category", "priority"):
            path = MODELS / f"distilbert_{l}"
            self.tok[l] = AutoTokenizer.from_pretrained(path)
            self.models[l] = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict_proba(self, texts, label):
        enc = self.tok[label](texts, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with self.torch.no_grad():
            proba = self.models[label](**enc).logits.softmax(-1).numpy()
        cfg = self.models[label].config.id2label
        return [cfg[i] for i in range(len(cfg))], proba


def load_backend():
    kind = os.getenv("MODEL_BACKEND", "baseline").lower()
    if kind == "distilbert":
        return DistilBertBackend()
    return BaselineBackend()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.backend = load_backend()  # loaded once, reused by every request
    yield


app = FastAPI(title="Support Ticket Classifier", version="1.0.0", lifespan=lifespan)


def classify(backend, texts: List[str]) -> List[Prediction]:
    c_classes, c_p = backend.predict_proba(texts, "category")
    p_classes, p_p = backend.predict_proba(texts, "priority")
    out = []
    for i in range(len(texts)):
        ci, pi = int(np.argmax(c_p[i])), int(np.argmax(p_p[i]))
        cc, pc = float(c_p[i][ci]), float(p_p[i][pi])
        out.append(Prediction(category=c_classes[ci], priority=p_classes[pi],
                              confidence=round(min(cc, pc), 4),
                              category_confidence=round(cc, 4), priority_confidence=round(pc, 4)))
    return out


@app.get("/health")
def health(request: Request):
    backend = getattr(request.app.state, "backend", None)
    if backend is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "model_backend": backend.name}


@app.post("/predict", response_model=Prediction)
def predict(ticket: TicketIn, request: Request):
    return classify(request.app.state.backend, [ticket.text])[0]


@app.post("/predict-batch", response_model=BatchOut)  # bonus
def predict_batch(batch: BatchIn, request: Request):
    preds = classify(request.app.state.backend, [t.text for t in batch.tickets])
    return BatchOut(count=len(preds), predictions=preds)
