# 5-minute demo script

| Time | What to show |
|---|---|
| 0:00-0:30 | Problem: route support tickets by category + priority. Show `reports/dataset_summary.md`. |
| 0:30-1:30 | Dataset build + stratified 70/15/15 split (`src/build_dataset.py`, `src/prepare_data.py`). Mention duplicates removed. |
| 1:30-2:30 | Baseline results + confusion matrices (`reports/confusion_*_word.png`) and 2-3 rows of `reports/error_analysis.md`. |
| 2:30-3:15 | Comparison table (`reports/model_comparison.md`) and the deployment decision (`docs/model_selection.md`). |
| 3:15-4:30 | Live: `uvicorn app.main:app`, open `/docs`, run `/predict`, an empty text (422), and `/predict-batch`. |
| 4:30-5:00 | `pytest -q` passing, PR merged, next steps (real data, DistilBERT, threshold for low-confidence tickets). |
