# Model comparison and deployment decision

Numbers below are from `reports/model_comparison.md` (validation set, 180 tickets).
Re-generate after training DistilBERT with `python src/train_distilbert.py && python src/compare_models.py`.

| Model | Accuracy (cat / prio) | Macro F1 (cat / prio) | Training time | Inference / ticket |
|---|---|---|---|---|
| TF-IDF (word 1-2gram) + LogReg | 0.939 / 0.767 | 0.936 / 0.762 | ~4 s per label (CPU, incl. grid search) | ~0.03 ms (CPU) |
| TF-IDF word+char + LogReg (bonus) | 0.939 / 0.767 | 0.936 / 0.762 | ~4 s per label | ~0.14 ms |
| DistilBERT (fine-tuned) | **fill in after running** | | typically 3-10 min per label on a T4 GPU | typically 10-30 ms on CPU, 3-8 ms on GPU |

> The DistilBERT row could not be produced inside the environment this project was generated in
> (no access to huggingface.co, no PyTorch). The training script is complete and untested here:
> run it on Colab/GPU and paste the results. The "typically" figures are general expectations, not measurements.

## Where each model is expected to win
* **Baseline is good enough:** short tickets with clear keywords ("charged twice", "password reset"). Category F1 is already ~0.94.
* **DistilBERT should help:** multi-issue tickets, paraphrases and typos (subword tokens), and negation / intensity
  for priority ("not urgent" vs "urgent"), which bag-of-words cannot model.
* **Neither can fix:** label noise. About 20% of priority labels in this synthetic data disagree with the urgency wording,
  which caps priority accuracy for every model.

## 5-line justification (edit after you have DistilBERT numbers)
1. Deploy the **TF-IDF + Logistic Regression** baseline unless DistilBERT beats it by more than ~3-5 points macro F1 on validation *and* test.
2. Speed: ~0.03 ms/ticket on a single CPU core vs. tens of ms for DistilBERT, so no GPU and no batching is needed.
3. Cost: the baseline runs on the smallest CPU instance, the model file is < 1 MB, and retraining takes seconds, enabling frequent retrains.
4. Interpretability: LogReg coefficients show which words drive a label, which helps support managers trust and debug it.
5. Keep DistilBERT as an upgrade path: the API supports `MODEL_BACKEND=distilbert`, so switching needs no code change.
