# Git workflow (branch -> PR -> review -> merge)

```bash
git checkout -b feature/ticket-classifier      # already created in the repo
git add . && git commit -m "feat: dataset, baseline, DistilBERT script, FastAPI endpoint"
git remote add origin <your-repo-url>
git push -u origin feature/ticket-classifier
# On GitHub: Open Pull Request -> request a reviewer -> address comments -> Merge
```

Suggested PR description: what changed, how to run (`pytest -q`, `uvicorn app.main:app`), metrics table, known limitations.
