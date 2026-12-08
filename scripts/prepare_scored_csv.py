"""One-time preprocessing script to compute SnowNLP sentiment scores for JD_review.csv.

Reads raw Hugging Face `dirtycomputer/JD_review` CSV, computes Chinese text sentiment
in parallel via SnowNLP, assigns reproducible Primary (30,000) / Holdout (40,000) splits,
and writes `data/jd_reviews_scored.csv` for fast downstream analysis.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from snownlp import SnowNLP

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_CSV = BASE_DIR / "data" / "JD_review.csv"
OUT_CSV = BASE_DIR / "data" / "jd_reviews_scored.csv"
SEED = 42
PRIMARY_N = 30_000


def _score_chunk(texts: List[str]) -> List[float]:
    results: List[float] = []
    for text in texts:
        cleaned = str(text).strip()
        if not cleaned or cleaned.lower() == "nan":
            results.append(float("nan"))
            continue
        try:
            # Cap extreme outlier text passed to SnowNLP (>300 chars are trimmed at P99~276 downstream)
            results.append(float(SnowNLP(cleaned[:300]).sentiments))
        except Exception:
            results.append(float("nan"))
    return results


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_CSV}")

    df = pd.read_csv(RAW_CSV, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    print(f"Loaded raw CSV: {len(df):,} rows, columns={list(df.columns)}", flush=True)

    # Map raw columns cleanly regardless of minor naming differences
    cols_lower = {c.lower(): c for c in df.columns}
    id_col = cols_lower.get("dataid") or cols_lower.get("review_id") or cols_lower.get("id")
    rating_col = cols_lower.get("rating") or cols_lower.get("score")
    text_col = cols_lower.get("comment") or cols_lower.get("review_text") or cols_lower.get("content")
    if not rating_col or not text_col:
        raise KeyError(f"Expected rating/comment columns not found in {list(df.columns)}")

    out = pd.DataFrame()
    out["review_id"] = df[id_col].astype(str) if id_col else [f"ROW_{i}" for i in range(len(df))]
    out["timestamp"] = pd.to_numeric(df[cols_lower["timestamp"]], errors="coerce") if "timestamp" in cols_lower else np.nan
    out["rating"] = pd.to_numeric(df[rating_col], errors="coerce")
    out["review_text"] = df[text_col].astype(str).str.strip()
    out["review_length"] = out["review_text"].str.len()

    # Reproducible Primary (30k) / Holdout (remaining 40k) split matching prior study
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(out))
    split_labels = np.full(len(out), "holdout", dtype=object)
    split_labels[perm[: min(PRIMARY_N, len(out))]] = "primary"
    out["split"] = split_labels

    texts = out["review_text"].tolist()
    print(f"Scoring {len(texts):,} reviews with SnowNLP...", flush=True)
    scores: List[float] = []
    for idx, text in enumerate(texts, 1):
        cleaned = str(text).strip()
        if not cleaned or cleaned.lower() == "nan":
            scores.append(float("nan"))
        else:
            try:
                scores.append(float(SnowNLP(cleaned[:300]).sentiments))
            except Exception:
                scores.append(float("nan"))
        if idx % 10000 == 0 or idx == len(texts):
            print(f"  Completed {idx:,}/{len(texts):,}", flush=True)

    out["sentiment_score"] = np.round(np.array(scores, dtype=np.float64), 6)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved scored CSV -> {OUT_CSV} ({len(out):,} rows)", flush=True)


if __name__ == "__main__":
    main()
