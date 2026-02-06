# words_apart/lexicon.py
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Iterable

__all__ = [
    "suggest_lexicon",
    "token_presence_stats",
    "coverage_by_lexicon",
]

def _quantile_bins(y: pd.Series, n_bins: int = 4) -> np.ndarray:
    """Return integer bin labels (0..k-1) using quantiles; fall back to median split."""
    try:
        bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
        return bins.to_numpy()
    except Exception:
        return (y > y.median()).astype(int).to_numpy()

def _z(v: pd.Series | np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    sd = v.std(ddof=0) if isinstance(v, pd.Series) else v.std()
    if sd <= 0:
        sd = 1.0
    mean = v.mean() if isinstance(v, pd.Series) else v.mean()
    return (v - mean) / sd

def _rank_for_token_stats(
    presence_vec: np.ndarray,
    y: pd.Series,
    n_bins: int = 4,
    corr_cap: float = 0.30,
) -> tuple[float, float, float, float]:
    """
    presence_vec: 0/1 per document
    Returns: (cov_all, cov_bal, corr, rank)
    rank = balanced_coverage * (1 - min(1, |corr|/corr_cap))
    """
    bins = _quantile_bins(y, n_bins=n_bins)
    cov_all = presence_vec.mean()

    # balanced coverage: mean of per-bin coverage
    cov_per_bin = []
    for b in sorted(np.unique(bins)):
        idx = np.where(bins == b)[0]
        cov_per_bin.append(presence_vec[idx].mean() if len(idx) else 0.0)
    cov_bal = float(np.mean(cov_per_bin)) if cov_per_bin else 0.0

    y_std = _z(y)
    corr = float(np.corrcoef(presence_vec, y_std)[0, 1]) if presence_vec.std() > 0 else 0.0
    pen = min(1.0, abs(corr) / corr_cap)
    rank = cov_bal * (1.0 - pen)
    return cov_all, cov_bal, corr, rank

def suggest_lexicon(
    df: pd.DataFrame,
    text_col: str,
    score_col: str,
    *,
    top_k: int = 150,
    min_docs: int = 5,
    n_bins: int = 4,
    corr_cap: float = 0.30,
) -> pd.DataFrame:
    """
    Suggest candidate tokens ranked by coverage with a mild penalty for strong correlation with the score.
    Expects `df[text_col]` to be preprocessed (e.g., lemmatized/stemmed, lowercased, stopwords removed).
    Returns columns: token, docs, cov_all, cov_bal, corr, rank (sorted desc).
    """
    s = df[text_col].fillna("").astype(str)
    y = pd.to_numeric(df[score_col], errors="coerce")
    mask = ~y.isna()
    s = s[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)

    token_sets = [set(x.split()) for x in s.tolist()]

    # document frequency for minimum docs filter
    from collections import Counter
    df_counts = Counter()
    for ts in token_sets:
        df_counts.update(ts)
    vocab = [t for t, c in df_counts.items() if c >= min_docs]
    if not vocab:
        return pd.DataFrame(columns=["token", "docs", "cov_all", "cov_bal", "corr", "rank"])

    rows = []
    for t in vocab:
        pres = np.fromiter((1 if t in ts else 0 for ts in token_sets), dtype=np.int8, count=len(token_sets))
        cov_all, cov_bal, corr, rank = _rank_for_token_stats(pres, y, n_bins=n_bins, corr_cap=corr_cap)
        rows.append(dict(token=t, docs=int(pres.sum()), cov_all=cov_all, cov_bal=cov_bal, corr=corr, rank=rank))

    out = pd.DataFrame(rows)
    return out.sort_values(["rank", "cov_bal", "docs"], ascending=[False, False, False]).head(top_k).reset_index(drop=True)

def token_presence_stats(
    texts: Iterable[str],
    y: pd.Series,
    token: str,
    *,
    n_bins: int = 4,
    corr_cap: float = 0.30,
) -> dict:
    """
    Compute docs count, coverage, balanced coverage, correlation, and rank for a single token.
    """
    token = str(token)
    texts = list(texts)
    pres = np.fromiter((1 if token in t.split() else 0 for t in texts), dtype=np.int8, count=len(texts))
    cov_all, cov_bal, corr, rank = _rank_for_token_stats(pres, y, n_bins=n_bins, corr_cap=corr_cap)
    return dict(token=token, docs=int(pres.sum()), cov_all=cov_all, cov_bal=cov_bal, corr=corr, rank=rank)

def coverage_by_lexicon(
    df: pd.DataFrame,
    text_col: str,
    score_col: str,
    lexicon: Iterable[str],
    *,
    n_bins: int = 4,
) -> tuple[dict, pd.DataFrame]:
    """
    Summarize coverage for a given lexicon.
    Returns:
      summary: dict with docs_any, cov_all, q1, q4, corr_any
      per_token_df: DataFrame with per-token coverage stats across bins.
    """
    s = df[text_col].fillna("").astype(str)
    y = pd.to_numeric(df[score_col], errors="coerce")
    mask = ~y.isna()
    texts = s[mask].reset_index(drop=True).tolist()
    y = y[mask].reset_index(drop=True)

    bins = _quantile_bins(y, n_bins=n_bins)
    low = np.where(bins == bins.min())[0]
    high = np.where(bins == bins.max())[0]

    lex = [str(w) for w in lexicon]
    pres_any = np.array([1 if any(w in t.split() for w in lex) else 0 for t in texts], dtype=np.int8)
    y_std = _z(y)
    corr_any = float(np.corrcoef(pres_any, y_std)[0, 1]) if pres_any.std() > 0 else 0.0

    overall = float(pres_any.mean())
    q1 = float(pres_any[low].mean()) if len(low) else 0.0
    q4 = float(pres_any[high].mean()) if len(high) else 0.0
    docs_any = int(pres_any.sum())

    rows = []
    for w in lex:
        pres = np.array([1 if w in t.split() else 0 for t in texts], dtype=np.int8)
        corr = float(np.corrcoef(pres, y_std)[0, 1]) if pres.std() > 0 else 0.0
        rows.append(dict(
            word=w,
            docs=int(pres.sum()),
            cov_all=float(pres.mean()),
            q1=float(pres[low].mean()) if len(low) else 0.0,
            q4=float(pres[high].mean()) if len(high) else 0.0,
            corr=corr,
        ))
    per_token = pd.DataFrame(rows)

    summary = dict(
        docs_any=docs_any,
        cov_all=overall,
        q1=q1,
        q4=q4,
        corr_any=corr_any,
    )
    return summary, per_token
