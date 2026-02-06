# words_apart_old/clusters.py
from __future__ import annotations
import numpy as np
from typing import List
from .core import WordsApart
from .utils import filtered_neighbors

def _require_sklearn():
    try:
        import sklearn  # noqa
        from sklearn.cluster import KMeans  # noqa
        from sklearn.metrics import silhouette_score  # noqa
    except Exception:
        raise ImportError("scikit-learn is required for clustering. Install: pip install scikit-learn")

def cluster_top_neighbors(
    wa: WordsApart,
    *,
    topn: int = 100,
    k: int | None = None,
    k_min: int = 2,
    k_max: int = 10,
    restrict_vocab: int = 50000,
    random_state: int = 13,
    min_cluster_size: int = 2,
    side: str = "pos",  # "pos" → +β̂, "neg" → −β̂
    return_dataframe: bool = False,
):
    _require_sklearn()
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    b = wa.beta_unit if wa.use_unit_beta else wa.beta
    vec = b if side == "pos" else -b

    pairs = filtered_neighbors(wa.kv, vec, topn=topn, restrict=restrict_vocab)
    words = [w for (w, _s) in pairs]
    if len(words) < max(2, k_min):
        raise ValueError("Not enough neighbors to cluster.")

    W = np.vstack([wa.kv.get_vector(w, norm=True).astype(np.float64) for w in words])  # unit rows

    def choose_k_auto(W, kmin, kmax):
        best_k, best_s = None, -1.0
        upper = min(kmax, max(kmin, W.shape[0]-1))
        for kk in range(max(2, kmin), max(2, upper) + 1):
            km = KMeans(n_clusters=kk, random_state=random_state, n_init="auto")
            labels = km.fit_predict(W)
            if len(set(labels)) <= 1 or np.max(np.bincount(labels)) <= 1:
                continue
            s = silhouette_score(W, labels)
            if s > best_s:
                best_s, best_k = s, kk
        return best_k if best_k is not None else max(2, kmin)

    k_use = int(k) if k is not None else choose_k_auto(W, k_min, k_max)
    km = KMeans(n_clusters=k_use, random_state=random_state, n_init="auto")
    labels = km.fit_predict(W)

    bu = b / max(float(np.linalg.norm(b)), 1e-12)
    clusters = []
    for cid in sorted(set(labels)):
        idx = np.where(labels == cid)[0]
        if len(idx) < min_cluster_size:
            continue
        Wc = W[idx]
        centroid = Wc.mean(axis=0); centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        cos_beta = float(centroid @ bu)
        cos_to_centroid = (Wc @ centroid).astype(float)
        coherence = float(np.mean(cos_to_centroid))

        rows = []
        for j in idx:
            w = words[j]
            ccent = float(W[j] @ centroid)
            cbeta = float(W[j] @ bu)
            rows.append((w, ccent, cbeta))
        rows.sort(key=lambda t: t[1], reverse=True)

        clusters.append({
            "id": int(cid),
            "size": int(len(idx)),
            "centroid_cos_beta": cos_beta,
            "coherence": coherence,
            "words": rows,
        })

    clusters.sort(key=lambda C: C["centroid_cos_beta"], reverse=True)

    if return_dataframe:
        import pandas as pd
        rows = []
        for rank, C in enumerate(clusters, 1):
            for (w, ccent, cbeta) in C["words"]:
                rows.append({
                    "cluster_rank": rank,
                    "cluster_id": C["id"],
                    "cluster_size": C["size"],
                    "cluster_centroid_cos_beta": C["centroid_cos_beta"],
                    "cluster_coherence": C["coherence"],
                    "word": w,
                    "cos_to_centroid": ccent,
                    "cos_to_beta": cbeta,
                    "side": side,
                })
        return pd.DataFrame(rows)

    return clusters

def print_clusters(clusters: List[dict], max_words: int = 12, *, side: str = "pos") -> None:
    """Pretty-print clusters produced by cluster_top_neighbors().
    Args:
        clusters: list of cluster dicts as returned by cluster_top_neighbors(..., return_dataframe=False)
        max_words: preview words per cluster
        side: "pos" to label as +β̂, "neg" to label as −β̂ in the header
    """
    pole = "+β̂" if side == "pos" else "−β̂"
    header = f"Themes among neighbors of {pole}"
    print(f"\n{header}\n" + "-" * len(header))
    for r, C in enumerate(clusters, 1):
        print(f"\nCluster {r}  (k-id={C['id']})")
        print(f"  size={C['size']}  centroid·β̂={C['centroid_cos_beta']:.3f}  coherence={C['coherence']:.3f}")
        print("  words:")
        for w, ccent, cbeta in C["words"][:max_words]:
            print(f"    {w:<18s}  cos(centroid)={ccent:.3f}  cos(β̂)={cbeta:.3f}")
