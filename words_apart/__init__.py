# words_apart_old/__init__.py
from .core import WordsApart
from .clusters import cluster_top_neighbors, print_clusters
from .utils import (
    load_embeddings, normalize_kv, compute_global_sif,
    build_doc_vectors, filtered_neighbors
)
from .lexicon import suggest_lexicon, coverage_by_lexicon, token_presence_stats


__all__ = [
    "WordsApart",
    "cluster_top_neighbors", "print_clusters",
    "load_embeddings", "normalize_kv", "compute_global_sif",
    "build_doc_vectors", "filtered_neighbors",
    "suggest_lexicon", "coverage_by_lexicon", "token_presence_stats"
]


from .stemming import stem, stem_series, load_stopwords, set_lemma_dictionary
__all__ += ["stem", "stem_series", "load_stopwords", "set_lemma_dictionary"]
