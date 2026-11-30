#!/usr/bin/env python3
"""
Precomputes a small lookup table of success rates by
(category, goal bucket, duration bucket), used by the app's
"similar historical campaigns" panel. Keeping this tiny and separate
from Kickstarter_clean.csv avoids loading the full 56MB file at runtime.
"""
import pandas as pd

GOAL_EDGES = [0, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, float("inf")]
GOAL_LABELS = ["< $1k", "$1k-5k", "$5k-10k", "$10k-25k", "$25k-50k", "$50k-100k", "$100k+"]

DUR_EDGES = [0, 10, 20, 30, 45, 60, float("inf")]
DUR_LABELS = ["<10d", "10-20d", "20-30d", "30-45d", "45-60d", "60d+"]

MIN_COUNT = 20

df = pd.read_csv("data/Kickstarter_clean.csv", usecols=["category", "goal", "duration_days", "target"])
df["goal_bucket"] = pd.cut(df["goal"], bins=GOAL_EDGES, labels=GOAL_LABELS, right=False)
df["duration_bucket"] = pd.cut(df["duration_days"], bins=DUR_EDGES, labels=DUR_LABELS, right=False)

grouped = (
    df.groupby(["category", "goal_bucket", "duration_bucket"], observed=True)["target"]
    .agg(success_rate="mean", count="count")
    .reset_index()
)
grouped = grouped[grouped["count"] >= MIN_COUNT]
grouped.to_csv("data/similarity_benchmarks.csv", index=False)
print(f"Saved {len(grouped)} buckets to data/similarity_benchmarks.csv "
      f"(dropped buckets with fewer than {MIN_COUNT} campaigns)")
