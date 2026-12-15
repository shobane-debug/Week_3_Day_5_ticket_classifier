"""Clean, de-duplicate, inspect class balance, and make stratified 70/15/15 splits.

Usage: python src/prepare_data.py
Outputs: data/processed/{train,val,test}.csv and reports/dataset_summary.md
"""
import re
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = "data/raw/tickets_raw.csv"
OUT = "data/processed"
SEED = 42


def clean_text(t: str) -> str:
    t = str(t).lower().strip()
    return re.sub(r"\s+", " ", t)


def main():
    df = pd.read_csv(RAW)
    n_raw = len(df)
    df = df.dropna(subset=["text", "category", "priority"])
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    n_clean = len(df)

    # Stratify on the *combined* label so both category and priority stay balanced.
    strat = df["category"] + "|" + df["priority"]
    counts = strat.value_counts()
    rare = counts[counts < 10].index
    # Tiny category|priority combos (e.g. General|High) cannot be split 3-ways, so for the
    # *split only* they are merged into the same category's Medium stratum. Labels are unchanged.
    strat = strat.where(~strat.isin(rare), df["category"] + "|Medium")

    train, temp = train_test_split(df, test_size=0.30, stratify=strat, random_state=SEED)
    strat_t = strat.loc[temp.index]
    val, test = train_test_split(temp, test_size=0.50, stratify=strat_t, random_state=SEED)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(f"{OUT}/{name}.csv", index=False)

    lines = ["# Dataset summary", "",
             f"- Raw rows: **{n_raw}**", f"- After cleaning + de-duplication: **{n_clean}** "
             f"({n_raw - n_clean} removed)", "",
             "| Split | Rows |", "|---|---|"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        lines.append(f"| {name} | {len(part)} |")
    for label in ["category", "priority"]:
        lines += ["", f"## Class counts: {label}", "",
                  "| Class | All | Train | Val | Test | % of all |", "|---|---|---|---|---|---|"]
        for c in df[label].value_counts().index:
            lines.append(f"| {c} | {(df[label]==c).sum()} | {(train[label]==c).sum()} | "
                         f"{(val[label]==c).sum()} | {(test[label]==c).sum()} | "
                         f"{(df[label]==c).mean()*100:.1f}% |")
    lines += ["", "## Category x Priority", "", pd.crosstab(df.category, df.priority).to_markdown()]
    open("reports/dataset_summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
