# words_apart_old/core.py
from __future__ import annotations
import numpy as np
from typing import Any, List, Union
from gensim.models import KeyedVectors
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

try:
    from scipy import stats as _scistats
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

from .utils import (
    compute_global_sif,
    build_doc_vectors,
    filtered_neighbors,
    load_embeddings,
)

WINDOW = 3
SIF_A = 1e-3

class WordsApart:
    """
    Analysis backend: builds per-essay vectors from SIF-weighted contexts around seeds,
    drops essays with no seed contexts, fits PCA→OLS→β (back-projected), and exposes
    β, stats, neighbors, and human-readable printouts.
    """

    def __init__(
        self,
        kv: Union[KeyedVectors, str],
        docs: List[Any],
        y: np.ndarray,
        lexicon: Any,
        *,
        l2_normalize_docs: bool = True,
        abtt_m_docs: int = 0,
        use_unit_beta: bool = True,
        N_PCA = 20
    ) -> None:
        self.kv = kv if isinstance(kv, KeyedVectors) else load_embeddings(kv)
        self.docs = docs
        self.y = np.asarray(y)
        self.lexicon = set(list(lexicon))

        # Retrofitting updates seed rows (copy)
        wc, tot = compute_global_sif(self.docs)

        # Per-essay matrix (drops essays w/o seed contexts)
        X_raw, keep = build_doc_vectors(
            self.docs, self.kv, self.lexicon,
            global_wc=wc, total_tokens=tot, window=WINDOW, sif_a=SIF_A,
        )
        if not np.any(keep):
            raise ValueError("No essays contain the lexicon for this concept; nothing to fit.")
        self.keep_mask = keep
        self.n_raw = len(self.docs); self.n_kept = int(keep.sum()); self.n_dropped = self.n_raw - self.n_kept
        self.docs_kept = [d for d, k in zip(self.docs, keep) if k]
        self.y_kept = self.y[keep]
        X = X_raw

        # Optional row-L2 + doc-level ABTT
        if l2_normalize_docs:
            X = self._row_l2_normalize(X)
        self._abtt_mu_docs = np.zeros(X.shape[1], dtype=np.float64)
        self._abtt_P_docs = np.eye(X.shape[1], dtype=np.float64)
        self.abtt_m_docs = int(abtt_m_docs)
        if self.abtt_m_docs > 0:
            X, self._abtt_mu_docs, self._abtt_P_docs = self._apply_abtt_matrix(X, m=self.abtt_m_docs)
        self.x = X

        # Standardize & PCA
        self.scaler_X = StandardScaler(); self.Xs = self.scaler_X.fit_transform(self.x)
        self.scaler_y = StandardScaler(); self.ys = self.scaler_y.fit_transform(self.y_kept.reshape(-1, 1)).ravel()
        self.pca = PCA(n_components=N_PCA, svd_solver="full")
        self.z = self.pca.fit_transform(self.Xs)

        # Fit β in doc space
        self.use_unit_beta = use_unit_beta
        self.beta = self._fit_beta()
        self.beta_unit = self._unit(self.beta) if self.use_unit_beta else self.beta

        # Calibration & diagnostics
        self._calibrate_effect()

    # ---------- Public API ----------
    def nbrs(self, sign: int = +1, n: int = 16, restrict_vocab: int = 10000):
        """Return list of (word, cosine, shift) for nearest neighbors to ±β̂ using base model (kv)."""
        b = self.beta_unit if self.use_unit_beta else self.beta
        vec = b if sign > 0 else -b
        out = []
        for w, sim in filtered_neighbors(self.kv, vec, topn=n, restrict=restrict_vocab):
            out.append((w, sim, float(self.kv[w].dot(vec))))
        return out

    def print_model_stats(self) -> None:
        """Pretty printer for model diagnostics."""
        print(f"Kept {self.n_kept} / {self.n_raw} essays (dropped {self.n_dropped} with no seed occurrence).")
        print("Model Statistics:")
        print(f"R² = {self.r2:.4f}")
        print(f"F-statistic = {self.f_stat:.4f}")
        ptxt = f"{self.f_pvalue:.6f}" if np.isfinite(self.f_pvalue) else "n/a (SciPy missing)"
        print(f"F-test p-value = {ptxt}")
        print("\nCalibration:")
        print(f"‖β‖ (SD(y) per +1.0 cosine) = {self.beta_norm_stdCN:.4f}")
        print(f"Δy per +0.10 cosine         = {self.delta_per_0p10_raw:.4f}")
        print(f"IQR(cos) effect (raw y)     = {self.iqr_effect_raw:.4f}")
        print(f"Corr(y, Xβ)                 = {self.y_corr_pred:.4f}")

    def top_similar_words(self, n: int = 10) -> None:
        b = self.beta_unit if self.use_unit_beta else self.beta
        print("\n--- Words aligned with β̂ ---")
        print(f"{'Word':<18} {'cos':>7} {'shift':>9}")
        for w, sim in filtered_neighbors(self.kv, b, topn=n):
            shift_score = float(self.kv[w].dot(b))
            print(f"{w:<18} {sim:>7.4f} {shift_score:>9.3f}")

        print("\n--- Words opposed to β̂ ---")
        print(f"{'Word':<18} {'cos':>7} {'shift':>9}")
        for w, sim in filtered_neighbors(self.kv, -b, topn=n):
            shift_score = float(self.kv[w].dot(-b))
            print(f"{w:<18} {sim:>7.4f} {shift_score:>9.3f}")

    def top_shifted_words(self, n: int = 10) -> None:
        b = self.beta_unit if self.use_unit_beta else self.beta
        cands = filtered_neighbors(self.kv, b, topn=n*100) + filtered_neighbors(self.kv, -b, topn=n*100)
        word_shifts = {}
        for w, sim in cands:
            if w not in word_shifts:
                word_shifts[w] = (float(self.kv[w].dot(b)), sim)
        pos = [(w, s, sim) for w, (s, sim) in word_shifts.items() if s > 0]
        neg = [(w, s, sim) for w, (s, sim) in word_shifts.items() if s < 0]
        pos.sort(key=lambda x: x[1], reverse=True)
        neg.sort(key=lambda x: x[1])

        print("\n--- Highest positive shift ---")
        print(f"{'Word':<18} {'shift':>9} {'cos':>7}")
        for w, s, sim in pos[:n]:
            print(f"{w:<18} {s:>9.3f} {sim:>7.4f}")

        print("\n--- Highest negative shift ---")
        print(f"{'Word':<18} {'shift':>9} {'cos':>7}")
        for w, s, sim in neg[:n]:
            print(f"{w:<18} {s:>9.3f} {sim:>7.4f}")

    # ---------- Internals ----------
    def _fit_beta(self) -> np.ndarray:
        ys = self.ys
        w_reg = np.linalg.solve(self.z.T @ self.z, self.z.T @ ys)
        y_pred = self.z @ w_reg
        resid = ys - y_pred
        n = len(ys); p = len(w_reg)
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
        self.r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        msr = (ss_tot - ss_res) / max(p, 1)
        mse = ss_res / (n - p - 1) if (n - p - 1) > 0 else np.inf
        self.f_stat = msr / mse if np.isfinite(mse) and mse > 0 else 0.0
        if _HAS_SCIPY and np.isfinite(mse):
            self.f_pvalue = 1 - _scistats.f.cdf(self.f_stat, p, n - p - 1)
        else:
            self.f_pvalue = np.nan

        beta_std = self.pca.components_.T.dot(w_reg)
        scale = np.where(self.scaler_X.scale_ > 0, self.scaler_X.scale_, 1.0)
        beta_docspace = beta_std / scale
        beta = self._abtt_P_docs.dot(beta_docspace)
        return beta

    def _calibrate_effect(self) -> None:
        self.beta_norm_stdCN = float(np.linalg.norm(self.beta))
        self.y_mean = float(getattr(self.scaler_y, "mean_", np.array([0.0]))[0])
        self.y_std  = float(getattr(self.scaler_y, "scale_", np.array([1.0]))[0])

        bu = self._unit(self.beta)
        x_unit = self._row_l2_normalize(self.x)
        cos_align = (x_unit @ bu).ravel()
        self.cos_align = cos_align

        yhat_std = (self.x @ self.beta).ravel()
        ys_std   = self.ys
        denom = np.std(ys_std) * np.std(yhat_std)
        self.y_corr_pred = float(np.corrcoef(ys_std, yhat_std)[0, 1]) if denom > 0 else 0.0

        delta_sd_per_0p10 = 0.10 * self.beta_norm_stdCN
        self.delta_per_0p10_raw = delta_sd_per_0p10 * self.y_std

        q75, q25 = np.percentile(cos_align, [75, 25])
        iqr_cos  = float(q75 - q25)
        self.iqr_effect_raw = iqr_cos * self.beta_norm_stdCN * self.y_std

    @staticmethod
    def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / max(n, eps)

    @staticmethod
    def _row_l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.maximum(norms, eps)
        return X / norms

    @staticmethod
    def _apply_abtt_matrix(X: np.ndarray, m: int):
        mu = X.mean(axis=0, dtype=np.float64)
        Xc = X - mu
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        top = Vt[:m, :]
        P = np.eye(Vt.shape[1], dtype=np.float64) - top.T @ top
        Xp = Xc @ P
        return Xp, mu, P
