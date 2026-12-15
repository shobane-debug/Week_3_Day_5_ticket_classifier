| Label | Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Training time | Inference / ticket |
|---|---|---|---|---|---|---|---|
| category | TF-IDF (word) + LogReg | 0.939 | 0.936 | 0.939 | 0.933 | 20.4 s (incl. grid search) | 0.09 ms |
| category | TF-IDF (word+char) + LogReg | 0.939 | 0.936 | 0.939 | 0.933 | 7.3 s (incl. grid search) | 0.55 ms |
| category | DistilBERT | _run `python src/train_distilbert.py`_ | | | | | |
| priority | TF-IDF (word) + LogReg | 0.767 | 0.762 | 0.750 | 0.745 | 4.9 s (incl. grid search) | 0.10 ms |
| priority | TF-IDF (word+char) + LogReg | 0.767 | 0.762 | 0.744 | 0.740 | 7.8 s (incl. grid search) | 0.77 ms |
| priority | DistilBERT | _run `python src/train_distilbert.py`_ | | | | | |
