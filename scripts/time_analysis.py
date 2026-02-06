# -*- coding: utf-8 -*-
"""
TIME-concept (spaCy anchors) → 3-group SSD-style contrast analysis
Returns tidy DataFrames instead of HTML.

This script is intentionally aligned to the ORIGINAL "self-concept" script structure:
- same global layout (no ctx refactor)
- same repro-pack artifacts + filenames
- same outputs + filenames + default pandas CSV encoding (no utf-8-sig)
- same pairwise/omnibus/clustering/snippet pipeline shape

What you get (same naming pattern as the original script):
- df_anchors_summary
- df_group_sizes
- df_omnibus
- df_pairwise
- df_clusters_summary
- df_clusters_members
- df_snippets_clusters_pos / df_snippets_clusters_neg  (FULL mode only)

Repro pack (same as original):
- X_essay_vectors.npy
- keep_idx.npy
- kept_meta.csv
- repro_config.json
- centroids.npy
- centroids_levels.json

Notes:
- Anchors for TIME are found with lemma rules + (optional) DATE/TIME entity tags if the model provides them.
- Snippets are SIF-weighted context windows around anchor/lexicon tokens.
- `snippet_anchor` is the anchor sentence, or both sentences if the token window crosses a boundary;
  `essay_text` is the whole original essay.


"""
##################### TO REPRODUCE WITHOUT TRANSCRIPTS ########################
LOAD_REPRO_PACK_ONLY = False  # set True to run without transcripts
###############################################################################

import os
import json
import itertools
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from tqdm.auto import tqdm, trange

USE_TQDM = True
def pbar(iterable=None, *, desc="", total=None):
    return tqdm(iterable, desc=desc, total=total, disable=not USE_TQDM)

# ---------- Embeddings backend ----------
from words_apart import load_embeddings, normalize_kv, filtered_neighbors

# ---------- spaCy (Polish) ----------
import spacy
try:
    nlp = spacy.load("pl_core_news_md")
except Exception:
    nlp = spacy.load("pl_core_news_sm")

# ---------- sklearn guard ----------
def _require_sklearn():
    try:
        import sklearn  # noqa
        from sklearn.cluster import KMeans  # noqa
        from sklearn.metrics import silhouette_score  # noqa
    except Exception:
        raise ImportError("scikit-learn is required. Install: pip install scikit-learn")


# =========================
# ====== CONFIG AREA ======
# =========================
MODEL_PATH     = r"D:\resources\NLP\PL\nkjp+wiki-lemmas-all-300-cbow-hs.txt\nkjp+wiki-lemmas-all-300-cbow-hs.kv" # DOWNLOAD FROM https://dsmodels.nlp.ipipan.waw.pl
DATA_PATH      = r"D:\Github\PersonalityDisorder\data\transcripts.csv"  # ISN"T SHIPPED IN THE REPO BECAUSE OF SENSITIVITY OF THE INTERVIEW TRANSCRIPTS

# Repro pack location (match original pattern)
REPRO_OUT = Path(r"D:\Github\PDPhenSSD\data\time_repro_pack")
REPRO_OUT.mkdir(parents=True, exist_ok=True)

TEXT_COL       = "text"
TYPE_COL       = "type"   # exactly three string labels

# Essay vector construction
WINDOW_TOKENS  = 3       # ±window tokens for SIF contexts
SIF_A          = 1e-3
ABTT_M         = 1       # model-level ABTT on word embeddings

# Permutations
N_PERM         = 5000
RANDOM_SEED    = 13
TOP_SNIPS_PER_CLUSTER = 100

# Neighbor & clustering params
RESTRICT_VOCAB = 50000
TOPN_NEIGHBORS = 100
CLUST_K_FIXED  = None    # set to an int for fixed-k; None = silhouette auto
CLUST_K_MIN    = 2
CLUST_K_MAX    = 5
CLUST_PREVIEW_TOP = 10   # words shown in summary; all words live in members df

# Snippet selection per cluster/side
TOP_SNIPS_PER_SIDE_PER_PAIR = 300     # cap per (+d) or (−d) per pair
MIN_SNIP_COSINE = None                # e.g., 0.15 to filter weak contexts

# Extra lexicon (OPTIONAL): tokens to include as snippet “seeds” in addition to anchors
EXTRA_LEXICON = set([])

# Output path (match original style)
OUTPUT_PATH = r"D:\Github\PDPhenSSD\results\time_results"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# =========================
# ====== UTILITIES ========
# =========================
def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / (n if n > eps else 1.0)

def unit_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)

def centroid_unit(X: np.ndarray) -> np.ndarray:
    Xu = unit_rows(X)
    c = Xu.mean(axis=0)
    return unit(c)

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(np.dot(a, b))


# ========================================
# ===== SIF contexts & essay vectors =====
# ========================================
def count_global_freq(token_seqs):
    wc = {}; total = 0
    for seq in pbar(token_seqs, desc="Counting global freq", total=len(token_seqs)):
        for t in seq:
            wc[t] = wc.get(t, 0) + 1
            total += 1
    return wc, total

def sif_weight(token, wc, total, a=SIF_A):
    f = wc.get(token, 0) / max(total, 1)
    return a / (a + f)

def contexts_around_positions(seq, positions, window):
    for i in positions:
        start = max(0, i - window)
        end   = min(len(seq), i + window + 1)
        yield i, [seq[j] for j in range(start, end) if j != i], (start, end)

def essay_vector_from_anchors_lemmas(lemma_seq, anchor_positions, wc, total, kv, window, a=SIF_A):
    occ = []
    D = kv.vector_size
    for _i, ctx, _span in contexts_around_positions(lemma_seq, anchor_positions, window):
        s = np.zeros(D, dtype=np.float64); wsum = 0.0
        for c in ctx:
            if c in kv:
                w = sif_weight(c, wc, total, a=a)
                s += w * kv.get_vector(c, norm=True)
                wsum += w
        if wsum > 0:
            occ.append(s / wsum)
    if not occ:
        return None
    v = np.mean(occ, axis=0)
    return unit(v)


# =======================================
# ====== Permutation test routines  =====
# =======================================
def omnibus_centroid_spread(centroids: dict[str, np.ndarray]) -> float:
    labs = list(centroids.keys())
    pairs = list(itertools.combinations(labs, 2))
    dists = [cosine_distance(centroids[a], centroids[b]) for a, b in pairs]
    return float(np.mean(dists)) if dists else 0.0

def permute_omnibus(X, labels, n_perm=N_PERM, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    levels = labels.unique().tolist()

    cent = {lab: centroid_unit(X[labels.values == lab]) for lab in levels}
    stat_obs = omnibus_centroid_spread(cent)

    n = X.shape[0]
    stats_bt = np.zeros(n_perm, dtype=float)
    for t in trange(n_perm, desc="Permuting (omnibus)", disable=not USE_TQDM):
        perm = rng.permutation(n)
        lblp = labels.values[perm]
        cent_t = {lab: centroid_unit(X[lblp == lab]) for lab in levels}
        stats_bt[t] = omnibus_centroid_spread(cent_t)

    p_one = (1 + np.sum(stats_bt >= stat_obs)) / (1 + n_perm)
    return stat_obs, p_one

def pairwise_centroid_test(X, labels, A, B, n_perm=N_PERM, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    XA = X[labels.values == A]; XB = X[labels.values == B]
    if XA.shape[0] < 2 or XB.shape[0] < 2:
        return np.nan, np.nan

    cA = centroid_unit(XA); cB = centroid_unit(XB)
    d_obs = cosine_distance(cA, cB)

    X_u = unit_rows(np.vstack([XA, XB]))
    nA, nB = XA.shape[0], XB.shape[0]
    n = X_u.shape[0]

    d_bt = np.zeros(n_perm, dtype=float)
    for t in trange(n_perm, desc=f"Permuting ({A} vs {B})", disable=not USE_TQDM):
        perm = rng.permutation(n)
        A_sel = perm[:nA]; B_sel = perm[nA:]
        cA_t = centroid_unit(X_u[A_sel])
        cB_t = centroid_unit(X_u[B_sel])
        d_bt[t] = cosine_distance(cA_t, cB_t)

    p_one = (1 + np.sum(d_bt >= d_obs)) / (1 + n_perm)
    return d_obs, p_one


# =======================================
# ====== Contrast clustering & df   =====
# =======================================
def cluster_neighbors_for_axis(
    kv,
    vec_unit: np.ndarray,
    *,
    topn: int = TOPN_NEIGHBORS,
    restrict_vocab: int = RESTRICT_VOCAB,
    k: int | None = CLUST_K_FIXED,
    k_min: int = CLUST_K_MIN,
    k_max: int = CLUST_K_MAX,
    random_state: int = RANDOM_SEED,
    min_cluster_size: int = 2,
):
    _require_sklearn()
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    pairs = filtered_neighbors(kv, vec_unit, topn=topn, restrict=restrict_vocab)
    words = [w for (w, _s) in pairs]
    if len(words) < max(2, k_min):
        return []

    W = np.vstack([kv.get_vector(w, norm=True).astype(np.float64) for w in words])
    d_hat = unit(vec_unit)

    # choose k
    if k is None:
        best_k, best_s = None, -1.0
        upper = min(k_max, max(k_min, W.shape[0] - 1))
        for kk in range(max(2, k_min), upper + 1):
            km = KMeans(n_clusters=kk, random_state=random_state, n_init="auto")
            lbl = km.fit_predict(W)
            if len(set(lbl)) <= 1 or np.max(np.bincount(lbl)) <= 1:
                continue
            s = silhouette_score(W, lbl)
            if s > best_s:
                best_s, best_k = s, kk
        k_use = best_k if best_k is not None else max(2, k_min)
    else:
        k_use = int(k)

    km = KMeans(n_clusters=k_use, random_state=random_state, n_init="auto")
    labels = km.fit_predict(W)

    clusters = []
    for cid in sorted(set(labels)):
        idx = np.where(labels == cid)[0]
        if len(idx) < min_cluster_size:
            continue
        Wc = W[idx]
        centroid = unit(Wc.mean(axis=0))
        cos_axis = float(centroid @ d_hat)
        coherence = float(np.mean(Wc @ centroid))
        rows = []
        for j in idx:
            w = words[j]
            c_cent = float(W[j] @ centroid)
            c_axis = float(W[j] @ d_hat)
            rows.append((w, c_cent, c_axis))
        rows.sort(key=lambda t: t[1], reverse=True)
        clusters.append({
            "size": int(len(idx)),
            "centroid_cos_axis": cos_axis,
            "coherence": coherence,
            "words": rows,   # keep all; summary view will trim
        })
    clusters.sort(key=lambda C: C["centroid_cos_axis"], reverse=True)
    return clusters

def clusters_to_dataframes(pair_label: str, side_label: str, clusters: list, preview_top: int = CLUST_PREVIEW_TOP):
    rows_sum, rows_mem = [], []
    for rank, C in enumerate(clusters, 1):
        top_words = ", ".join([w for (w, _cc, _ca) in C["words"][:preview_top]])
        rows_sum.append({
            "pair": pair_label,
            "side": side_label,
            "cluster_rank": rank,
            "size": int(C["size"]),
            "centroid_cos_axis": float(C["centroid_cos_axis"]),
            "coherence": float(C["coherence"]),
            "top_words": top_words,
        })
        for (w, ccent, caxis) in C["words"]:
            rows_mem.append({
                "pair": pair_label,
                "side": side_label,
                "cluster_rank": rank,
                "word": w,
                "cos_to_centroid": float(ccent),
                "cos_to_axis": float(caxis),
            })
    df_sum = pd.DataFrame(rows_sum, columns=[
        "pair","side","cluster_rank","size","centroid_cos_axis","coherence","top_words"
    ])
    df_mem = pd.DataFrame(rows_mem, columns=[
        "pair","side","cluster_rank","word","cos_to_centroid","cos_to_axis"
    ])
    return df_sum, df_mem


# ==========================================
# ===== TIME anchors (aligned section) =====
# ==========================================
TIME_ADVERB_LEMMAS = {
    "dzisiaj", "dziś", "jutro", "wczoraj", "teraz", "wkrótce", "później", "wcześnie",
    "niedługo", "niebawem", "przedtem", "potem", "kiedyś", "dawniej", "natychmiast",
    "zawsze", "często", "rzadko", "czasami", "czasem", "niekiedy", "czas",
    "przeszłość", "teraźniejszość", "przyszłość",
}
TIME_NOUN_LEMMAS = {
    "rok", "lata", "miesiąc", "tydzień", "dzień", "pora", "godzina", "minuta", "sekunda",
    "wieczór", "ranek", "rano", "południe", "popołudnie", "noc",
    "wiosna", "lato", "jesień", "zima",
    "poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela",
    "styczeń", "luty", "marzec", "kwiecień", "maj", "czerwiec", "lipiec", "sierpień", "wrzesień",
    "październik", "listopad", "grudzień",
}
TIME_UNITS = {
    "rok", "lata", "lat", "miesiąc", "miesiące", "miesięcy", "tydzień", "tygodnie", "tygodni",
    "dzień", "dni", "godzina", "godziny", "godzin", "minuta", "minuty", "minut",
    "sekunda", "sekundy", "sekund",
}

def find_time_anchor_positions(doc):
    """
    Anchor rules:
      - token has ent_type_ DATE/TIME (if the spaCy model provides it)
      - temporal adverbs/nouns by lemma
      - [NUM + UNIT] anchors on UNIT token
    """
    idx = set()
    for i, tok in enumerate(doc):
        if tok.ent_type_ in {"DATE", "TIME"}:
            idx.add(i)
            continue

        lem = tok.lemma_.lower()
        if lem in TIME_ADVERB_LEMMAS or lem in TIME_NOUN_LEMMAS:
            idx.add(i)
            continue

        if tok.like_num and i + 1 < len(doc) and doc[i + 1].lemma_.lower() in TIME_UNITS:
            idx.add(i + 1)
            continue
        if lem in TIME_UNITS and i > 0 and doc[i - 1].like_num:
            idx.add(i)
            continue

    return sorted(idx)


# =======================================
# ======== Snippets for contrasts =======
# =======================================
@lru_cache(maxsize=200000)
def _sif_weight_cached(tok: str, a: float, total_tokens: int, wc_items_tuple):
    wc = dict(wc_items_tuple)
    f = wc.get(tok, 0) / max(total_tokens, 1)
    return a / (a + f)

@lru_cache(maxsize=200000)
def _kv_vec_cached(tok: str):
    try:
        return kv.get_vector(tok, norm=True)  # unit vector
    except KeyError:
        return None

def _build_doc_prefix_sums(lemmas: list[str], *, wc_items_tuple, total_tokens: int, a: float):
    D = kv.vector_size
    L = len(lemmas)
    V_tokens = np.zeros((L, D), dtype=np.float64)
    w_tokens = np.zeros(L, dtype=np.float64)

    for i, tok in enumerate(lemmas):
        v = _kv_vec_cached(tok)
        if v is None:
            continue
        ai = _sif_weight_cached(tok, a, total_tokens, wc_items_tuple)
        V_tokens[i, :] = ai * v
        w_tokens[i] = ai

    V_cumsum = np.vstack([np.zeros((1, D), dtype=np.float64), np.cumsum(V_tokens, axis=0)])
    w_cumsum = np.concatenate([[0.0], np.cumsum(w_tokens)])
    return V_cumsum, w_cumsum, V_tokens, w_tokens

def snippet_anchor_from_window(doc, token_index: int, window_span: tuple[int,int]):
    """
    If the ±window tokens around anchor stay inside the anchor's sentence → that sentence.
    Else return the concatenation of the two sentences that bound the window (minimal span).
    """
    sents = list(doc.sents)
    if not sents:
        return doc.text

    idx_to_sent = np.zeros(len(doc), dtype=int)
    for si, s in enumerate(sents):
        for t in s:
            idx_to_sent[t.i] = si

    s_idx_anchor = int(idx_to_sent[token_index])

    start, end = window_span  # [start, end)
    start = max(0, min(start, len(doc) - 1))
    end_tok = max(start, min(len(doc) - 1, max(start, end - 1)))

    start_sent = int(idx_to_sent[start])
    end_sent = int(idx_to_sent[end_tok])

    if (start_sent == s_idx_anchor) and (end_sent == s_idx_anchor):
        return sents[s_idx_anchor].text
    else:
        s_min = min(start_sent, s_idx_anchor, end_sent)
        s_max = max(start_sent, s_idx_anchor, end_sent)
        return " ".join(sents[k].text for k in range(s_min, s_max + 1))

def collect_seed_positions(lemmas, doc_anchor_positions, seeds_for_snips):
    if not seeds_for_snips:
        return list(doc_anchor_positions)
    extra_idx = [i for i, t in enumerate(lemmas) if t in seeds_for_snips]
    return sorted(set(doc_anchor_positions).union(extra_idx))

def snippets_for_clusters(
    pair_label: str,
    side_label: str,
    clusters: list[dict],
    *,
    allowed_doc_ids: list[int],
    merged_seed_positions: list[list[int]],
    kept_docs: list,
    kept_lemmas: list[list[str]],
    doc_prefix: list,
    top_snips_per_cluster: int = TOP_SNIPS_PER_CLUSTER,
    min_cosine: float | None = MIN_SNIP_COSINE,
) -> pd.DataFrame:
    """
    For each cluster, compute SIF windows around seed positions and cosine them
    against the CLUSTER CENTROID unit vector. Only scans docs in allowed_doc_ids.
    """
    rows = []
    for rank, C in pbar(enumerate(clusters, 1),
                        desc=f"Snippets for clusters ({pair_label} {side_label})",
                        total=len(clusters)):
        member_words = [w for (w, _cc, _ca) in C["words"]]
        if not member_words:
            continue
        vecs = [kv.get_vector(w, norm=True) for w in member_words if w in kv]
        if not vecs:
            continue
        centroid_u = unit(np.mean(np.vstack(vecs), axis=0))

        local_rows = []
        for doc_id in allowed_doc_ids:
            doc   = kept_docs[doc_id]
            lemmas = kept_lemmas[doc_id]
            pos_list = merged_seed_positions[doc_id]
            if not pos_list:
                continue

            V_cumsum, w_cumsum, V_tokens, w_tokens = doc_prefix[doc_id]
            L = len(lemmas)
            for i in pos_list:
                start = max(0, i - WINDOW_TOKENS)
                end   = min(L, i + WINDOW_TOKENS + 1)

                sum_vec = (V_cumsum[end, :] - V_cumsum[start, :]) - V_tokens[i, :]
                sum_w   = (w_cumsum[end]   - w_cumsum[start])     - w_tokens[i]
                if sum_w <= 0:
                    continue

                occ_vec = unit(sum_vec / sum_w)
                cos = float(occ_vec @ centroid_u)
                if (min_cosine is not None) and (cos < min_cosine):
                    continue

                snippet = snippet_anchor_from_window(doc, i, (start, end))
                local_rows.append({
                    "pair": pair_label,
                    "side": side_label,
                    "cluster_rank": rank,
                    "doc_id": doc_id,
                    "cosine": cos,
                    "seed": lemmas[i],
                    "snippet_anchor": snippet,
                    "essay_text": doc.text,
                    "window_span_start": start,
                    "window_span_end": end,
                })

        if local_rows:
            df_loc = (pd.DataFrame(local_rows)
                        .sort_values("cosine", ascending=False)
                        .head(top_snips_per_cluster)
                        .reset_index(drop=True))
            rows.append(df_loc)

    if not rows:
        return pd.DataFrame(columns=[
            "pair","side","cluster_rank","doc_id","cosine","seed",
            "snippet_anchor","essay_text","window_span_start","window_span_end"
        ])
    return pd.concat(rows, ignore_index=True)


# ==========================
# ========== RUN ===========
# ==========================

# Embeddings (L2 + ABTT) are needed in both modes for clustering neighbors
kv = normalize_kv(load_embeddings(MODEL_PATH), l2=True, abtt_m=ABTT_M)

if LOAD_REPRO_PACK_ONLY:
    # ---------- Load repro pack (NO transcripts) ----------
    X = np.load(REPRO_OUT / "X_essay_vectors.npy")
    kept_meta = pd.read_csv(REPRO_OUT / "kept_meta.csv")

    labels = pd.Series(kept_meta["group"].astype(str).values)
    keep_idx = kept_meta["orig_index"].astype(int).tolist() if "orig_index" in kept_meta.columns else list(range(len(labels)))

    levels = sorted(labels.unique().tolist())
    if len(levels) != 3:
        raise ValueError(f"Expected exactly 3 groups in '{TYPE_COL}', found: {levels}")

    # No transcript-derived structures in this mode
    df = None
    labels_all = None
    texts = None
    docs = None
    lemma_seqs = None
    anchor_pos = None
    wc = None
    total = None
    wc_items_tuple = None
    doc_prefix = None
    kept_docs = None
    kept_lemmas = None
    kept_texts = None
    kept_anchors = None
    merged_seed_positions = None

    # Group ids refer to ROWS IN X (0..n_kept-1)
    group_doc_ids = {
        lab: kept_meta.index[kept_meta["group"].astype(str) == lab].tolist()
        for lab in levels
    }

else:
    # ---------- Full mode (WITH transcripts) ----------
    df = pd.read_excel(DATA_PATH) if DATA_PATH.lower().endswith(".xlsx") else pd.read_csv(DATA_PATH, encoding="utf-8")
    if TEXT_COL not in df.columns or TYPE_COL not in df.columns:
        raise ValueError(f"Data must have '{TEXT_COL}' and '{TYPE_COL}' columns.")

    texts = df[TEXT_COL].fillna("").astype(str).tolist()

    # IMPORTANT: keep sentence boundaries; NER can be enabled/disabled depending on your model.
    # Original SELF script used disable=["ner"], but TIME can leverage DATE/TIME tags if present.
    # If you want STRICT reproducibility vs your previous TIME run, keep this line consistent with that run.
    docs = list(pbar(nlp.pipe(texts), desc="spaCy parsing", total=len(texts)))

    # Lemmas & anchors
    lemma_seqs, anchor_pos = [], []
    for doc in docs:
        lemma_seqs.append([t.lemma_.lower() for t in doc])
        anchor_pos.append(find_time_anchor_positions(doc))

    # Global SIF stats
    wc, total = count_global_freq(lemma_seqs)
    wc_items_tuple = tuple(wc.items())  # for hashing in the cache

    # Prefix sums for fast snippet scoring (transcript-derived; only in full mode)
    doc_prefix = []
    for lemmas in lemma_seqs:
        V_cum, w_cum, V_tok, w_tok = _build_doc_prefix_sums(
            lemmas, wc_items_tuple=wc_items_tuple, total_tokens=total, a=SIF_A
        )
        doc_prefix.append((V_cum, w_cum, V_tok, w_tok))

    # Essay vectors (skip essays without anchors)
    X_list, keep_idx, anchors_count = [], [], []
    for i, (lemmas, pos) in enumerate(
        pbar(zip(lemma_seqs, anchor_pos), desc="Building essay vectors", total=len(lemma_seqs))
    ):
        anchors_count.append(len(pos))
        if not pos:
            continue
        v = essay_vector_from_anchors_lemmas(lemmas, pos, wc, total, kv, WINDOW_TOKENS, SIF_A)
        if v is not None:
            X_list.append(v)
            keep_idx.append(i)

    if not X_list:
        raise ValueError("No essays contained usable time anchors/contexts.")

    X = np.vstack(X_list)
    labels_all = df[TYPE_COL].astype(str).tolist()
    labels = pd.Series([labels_all[i] for i in keep_idx])

    levels = sorted(labels.unique().tolist())
    if len(levels) != 3:
        raise ValueError(f"Expected exactly 3 groups in '{TYPE_COL}', found: {levels}")

    # Map kept doc indices → their group labels (doc_id refers to kept_docs index)
    kept_labels = [labels_all[i] for i in keep_idx]
    group_doc_ids = {lab: [] for lab in levels}
    for i, lab in enumerate(kept_labels):
        group_doc_ids[lab].append(i)

    kept_docs    = [docs[i] for i in keep_idx]
    kept_lemmas  = [lemma_seqs[i] for i in keep_idx]
    kept_texts   = [texts[i] for i in keep_idx]
    kept_anchors = [anchors_count[i] for i in keep_idx]

    # -----------------------------------------
    # SAVE REPRODUCIBLE EMBEDDING ARTIFACTS
    # (safe: no transcripts in these files)
    # -----------------------------------------
    np.save(REPRO_OUT / "X_essay_vectors.npy", X.astype(np.float32))               # (n_kept, D)
    np.save(REPRO_OUT / "keep_idx.npy", np.asarray(keep_idx, dtype=np.int32))     # (n_kept,)

    df_kept_meta = pd.DataFrame({
        "row_in_X": np.arange(len(keep_idx), dtype=int),  # 0..n_kept-1
        "orig_index": np.asarray(keep_idx, dtype=int),    # original df row index
        "group": labels.values.astype(str),               # aligned with X
    })
    df_kept_meta.to_csv(REPRO_OUT / "kept_meta.csv", index=False)

    repro_config = {
        "MODEL_PATH": str(MODEL_PATH),
        "DATA_PATH": "<REDACTED>",
        "TEXT_COL": TEXT_COL,
        "TYPE_COL": TYPE_COL,
        "WINDOW_TOKENS": int(WINDOW_TOKENS),
        "SIF_A": float(SIF_A),
        "ABTT_M": int(ABTT_M),
        "N_PERM": int(N_PERM),
        "RANDOM_SEED": int(RANDOM_SEED),
        "RESTRICT_VOCAB": int(RESTRICT_VOCAB),
        "TOPN_NEIGHBORS": int(TOPN_NEIGHBORS),
        "CLUST_K_FIXED": None if CLUST_K_FIXED is None else int(CLUST_K_FIXED),
        "CLUST_K_MIN": int(CLUST_K_MIN),
        "CLUST_K_MAX": int(CLUST_K_MAX),
        "NOTE": (
            "This pack reproduces embedding-space analyses without transcripts. "
            "Text-derived outputs (snippets, spaCy parsing, lemma sequences) are not included."
        ),
    }
    with open(REPRO_OUT / "repro_config.json", "w", encoding="utf-8") as f:
        json.dump(repro_config, f, ensure_ascii=False, indent=2)

    print(f"[repro_pack] Saved: {REPRO_OUT}")

    # Build merged seed positions (anchors ∪ EXTRA_LEXICON hits)
    seeds_for_snips = set(EXTRA_LEXICON or [])
    merged_seed_positions = [
        collect_seed_positions(kept_lemmas[i], anchor_pos[keep_idx[i]], seeds_for_snips)
        for i in range(len(keep_idx))
    ]


# ----- Summaries (match original columns)
df_anchors_summary = pd.DataFrame([{
    "n_total_texts": (len(texts) if texts is not None else np.nan),
    "n_kept": X.shape[0],
    "n_dropped": ((len(texts) - X.shape[0]) if texts is not None else np.nan),
    "anchors_per_kept_mean": (float(np.mean(kept_anchors)) if kept_anchors is not None else np.nan),
    "anchors_per_kept_median": (float(np.median(kept_anchors)) if kept_anchors is not None else np.nan),
    "window_tokens": WINDOW_TOKENS,
    "sif_a": SIF_A,
    "abtt_m": ABTT_M,
}])

df_group_sizes = (
    pd.Series(labels.values, name="group")
      .value_counts()
      .rename_axis("group").reset_index(name="n_kept")
      .sort_values("group").reset_index(drop=True)
)

# ----- Omnibus & pairwise
stat_obs, p_omni = permute_omnibus(X, labels, n_perm=N_PERM, seed=RANDOM_SEED)
df_omnibus = pd.DataFrame([{"mean_pairwise_centroid_distance": stat_obs, "p_one_sided": p_omni}])

rows_pw = []
centroids = {lab: centroid_unit(X[labels.values == lab]) for lab in levels}

# Save centroids in a stable, order-explicit way (match original)
centroid_mat = np.vstack([centroids[lab] for lab in levels]).astype(np.float32)
np.save(REPRO_OUT / "centroids.npy", centroid_mat)
with open(REPRO_OUT / "centroids_levels.json", "w", encoding="utf-8") as f:
    json.dump({"levels_order": levels}, f, ensure_ascii=False, indent=2)

# =========================================
#     Per-essay distances to centroids
# =========================================
dist_rows = []
if (not LOAD_REPRO_PACK_ONLY) and (labels_all is not None):
    for local_i, global_i in enumerate(keep_idx):
        vec_u = X[local_i]  # unit essay vector
        row = {
            "orig_index": global_i,                 # index in original df
            TYPE_COL: labels_all[global_i],         # original group label
        }
        for lab in levels:
            c = centroids[lab]
            row[f"dist_to_{lab}"] = 1.0 - float(vec_u @ c)
        dist_rows.append(row)
else:
    # repro-only: still output distances table (mode-safe)
    for row_in_X in range(X.shape[0]):
        vec_u = X[row_in_X]
        row = {
            "row_in_X": int(row_in_X),
            "group": str(labels.iloc[row_in_X]),
        }
        for lab in levels:
            c = centroids[lab]
            row[f"dist_to_{lab}"] = 1.0 - float(vec_u @ c)
        dist_rows.append(row)

df_doc_centroid_distances = pd.DataFrame(dist_rows)

# Attach distances back to df in FULL mode, exactly like original behavior
if df is not None:
    for lab in levels:
        col = f"dist_to_{lab}"
        if col in df_doc_centroid_distances.columns:
            # map by orig_index
            mapping = dict(zip(df_doc_centroid_distances["orig_index"], df_doc_centroid_distances[col]))
            df[col] = df.index.map(mapping)

    # optional diffs if those labels exist
    if all(f"dist_to_{x}" in df.columns for x in ["CONTROL", "BPD", "NPD"]):
        df["control_vs_bpd_diff"] = df["dist_to_CONTROL"] - df["dist_to_BPD"]
        df["control_vs_npd_diff"] = df["dist_to_CONTROL"] - df["dist_to_NPD"]
        df["npd_vs_bpd_diff"] = df["dist_to_NPD"] - df["dist_to_BPD"]

for (A, B) in itertools.combinations(levels, 2):
    dist, p = pairwise_centroid_test(X, labels, A, B, n_perm=N_PERM, seed=RANDOM_SEED)
    rows_pw.append({"pair": f"{A} vs {B}", "centroid_distance": dist, "p_one_sided": p})
df_pairwise = pd.DataFrame(rows_pw).sort_values("pair").reset_index(drop=True)

# ----- Contrast clustering per pair + snippets
all_sum, all_mem = [], []
all_snips_pos, all_snips_neg = [], []

for (A, B) in itertools.combinations(levels, 2):
    pair_label = f"{A} vs {B}"
    cA = centroids[A]; cB = centroids[B]
    d_AB = unit(cA - cB)   # +d: A-like, −d: B-like

    cl_pos = cluster_neighbors_for_axis(kv, d_AB)
    cl_neg = cluster_neighbors_for_axis(kv, -d_AB)

    df_sum_pos, df_mem_pos = clusters_to_dataframes(pair_label, f"+d (more {A}-like)", cl_pos, CLUST_PREVIEW_TOP)
    df_sum_neg, df_mem_neg = clusters_to_dataframes(pair_label, f"−d (more {B}-like)", cl_neg, CLUST_PREVIEW_TOP)

    all_sum.append(df_sum_pos); all_sum.append(df_sum_neg)
    all_mem.append(df_mem_pos); all_mem.append(df_mem_neg)

    # FULL mode only: snippets (original behavior: only if transcripts exist)
    if not LOAD_REPRO_PACK_ONLY:
        df_snip_pos = snippets_for_clusters(
            pair_label, "+d", cl_pos,
            allowed_doc_ids=group_doc_ids[A],
            merged_seed_positions=merged_seed_positions,
            kept_docs=kept_docs,
            kept_lemmas=kept_lemmas,
            doc_prefix=doc_prefix,
            top_snips_per_cluster=TOP_SNIPS_PER_CLUSTER,
            min_cosine=MIN_SNIP_COSINE,
        )
        df_snip_neg = snippets_for_clusters(
            pair_label, "−d", cl_neg,
            allowed_doc_ids=group_doc_ids[B],
            merged_seed_positions=merged_seed_positions,
            kept_docs=kept_docs,
            kept_lemmas=kept_lemmas,
            doc_prefix=doc_prefix,
            top_snips_per_cluster=TOP_SNIPS_PER_CLUSTER,
            min_cosine=MIN_SNIP_COSINE,
        )
        all_snips_pos.append(df_snip_pos)
        all_snips_neg.append(df_snip_neg)

# ----- Pack outputs
df_clusters_summary = (pd.concat(all_sum, ignore_index=True) if all_sum else
                       pd.DataFrame(columns=["pair","side","cluster_rank","size","centroid_cos_axis","coherence","top_words"]))
df_clusters_members = (pd.concat(all_mem, ignore_index=True) if all_mem else
                       pd.DataFrame(columns=["pair","side","cluster_rank","word","cos_to_centroid","cos_to_axis"]))

# Snippets outputs (FULL mode only)
if not LOAD_REPRO_PACK_ONLY:
    df_snippets_clusters_pos = (pd.concat(all_snips_pos, ignore_index=True) if all_snips_pos else
                                pd.DataFrame(columns=[
                                    "pair","side","cluster_rank","doc_id","cosine","seed",
                                    "snippet_anchor","essay_text","window_span_start","window_span_end"
                                ]))
    df_snippets_clusters_neg = (pd.concat(all_snips_neg, ignore_index=True) if all_snips_neg else
                                pd.DataFrame(columns=df_snippets_clusters_pos.columns))


# ==========================
# ===== Save outputs =======
# ==========================
os.makedirs(OUTPUT_PATH, exist_ok=True)
# Filenames aligned to original script pattern (but TIME-specific directory)
df_anchors_summary.to_csv(f"{OUTPUT_PATH}/self_anchors_summary.csv", index=False)
df_group_sizes.to_csv(f"{OUTPUT_PATH}/self_group_sizes.csv", index=False)
df_omnibus.to_csv(f"{OUTPUT_PATH}/self_omnibus_test.csv", index=False)
df_pairwise.to_csv(f"{OUTPUT_PATH}/self_pairwise_tests.csv", index=False)
df_clusters_summary.to_csv(f"{OUTPUT_PATH}/self_contrast_clusters_summary.csv", index=False)
df_clusters_members.to_csv(f"{OUTPUT_PATH}/self_contrast_clusters_members.csv", index=False)

if not LOAD_REPRO_PACK_ONLY:
    df_snippets_clusters_pos.to_csv(f"{OUTPUT_PATH}/self_snippets_contrast_clusters_pos.csv", index=False)
    df_snippets_clusters_neg.to_csv(f"{OUTPUT_PATH}/self_snippets_contrast_clusters_neg.csv", index=False)

if df is not None:
    df.to_csv(f"{OUTPUT_PATH}/df_with_distances.csv", index=False)
else:
    df_doc_centroid_distances.to_csv(f"{OUTPUT_PATH}/doc_centroid_distances.csv", index=False)

print(f"[done] Results saved in: {OUTPUT_PATH}")