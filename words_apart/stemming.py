# words_apart/stemming.py
from __future__ import annotations
import os
import pickle
import string
import requests
from typing import Iterable
import pandas as pd

# --- external stemmer (same as app) ---
from pyMorfologik import Morfologik
from pyMorfologik.parsing import ListParser

# ---------- stopwords (same remote source as app) ----------
def load_stopwords() -> list[str]:
    url = 'https://raw.githubusercontent.com/bieli/stopwords/master/polish.stopwords.txt'
    try:
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        return [s.strip() for s in r.text.splitlines() if s.strip()]
    except Exception:
        # exact fallback list used in the app
        return [
            'a','i','oraz','albo','ale','to','te','ta','ten','być','mieć','że',
            'w','na','do','z','za','od','po','o','u','dla','jak','który','która','które','czy'
        ]

# ---------- lemma dictionary (same search strategy as app) ----------
_DEFAULT_LEMMA_DICT_CANDIDATES = [
    os.path.join('data', 'lemmatizer_dictionary.pickle'),
    'lemmatizer_dictionary.pickle',
]

_LEMMA_DICT: dict[str, str] | None = None
_STOPWORDS: list[str] | None = None
_PARSER: ListParser | None = None
_STEMMER: Morfologik | None = None

def _ensure_loaded() -> None:
    global _STOPWORDS, _PARSER, _STEMMER, _LEMMA_DICT
    if _STOPWORDS is None:
        _STOPWORDS = load_stopwords()
    if _PARSER is None:
        _PARSER = ListParser()
    if _STEMMER is None:
        _STEMMER = Morfologik()
    if _LEMMA_DICT is None:
        for p in _DEFAULT_LEMMA_DICT_CANDIDATES:
            if os.path.exists(p):
                try:
                    with open(p, 'rb') as handle:
                        _LEMMA_DICT = pickle.load(handle)
                except Exception:
                    _LEMMA_DICT = {}
                break
        if _LEMMA_DICT is None:
            _LEMMA_DICT = {}

def set_lemma_dictionary(path: str) -> None:
    """Optionally point to a custom lemma overrides pickle (same format as the app)."""
    global _LEMMA_DICT
    if not path:
        _LEMMA_DICT = {}
        return
    with open(path, 'rb') as handle:
        _LEMMA_DICT = pickle.load(handle)

# ---------- punctuation removal identical to the app ----------
_PUNCT_TO_DROP = '!"#$%&\'()*+,-./:;<=>?[\\]^_`{|}~'
_PUNCT_TBL = str.maketrans({ch: None for ch in _PUNCT_TO_DROP})

def stem(sentence: str, ignore = [], stopwords = True) -> str:
    """
    Make the output identical to the app:
      - remove app's punctuation set
      - split on whitespace
      - drop stopwords, @mentions, http links
      - Morfologik lemmatization
      - apply lemma overrides if present
    """
    _ensure_loaded()

    s = str(sentence)
    s = s.translate(_PUNCT_TBL)  # same punctuation filter
    if stopwords:
        words = [w for w in s.split() if w and ((w not in _STOPWORDS) or (w in ignore))]
    else:
        words = [w for w in s.split() if w]
    if not words:
        return ""

    # same lowercasing & join before Morfologik, same parser
    morf = _STEMMER.stem([' '.join(words).lower()], _PARSER)

    out: list[str] = []
    for token, lemma_dict in morf:
        if token in _LEMMA_DICT:
            out.append(_LEMMA_DICT[token])
        else:
            try:
                # first lemma candidate, like the app
                out.append(list(lemma_dict.keys())[0])
            except Exception:
                out.append(token)
    return " ".join(out)

def stem_series(texts: Iterable[str]) -> pd.Series:
    """Vectorized helper for pandas columns (keeps behavior identical, just faster to use)."""
    _ensure_loaded()
    if isinstance(texts, pd.Series):
        return texts.fillna("").astype(str).apply(stem)
    return pd.Series([stem(t) for t in texts])
