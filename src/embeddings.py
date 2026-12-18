"""Text embedding helper shared by SemDeDup, decontamination, and diversity sampling.

Two backends are supported:
  - "tfidf": fast, lightweight, zero-download CPU vectors (great for local smoke tests).
  - "sentence-transformers": dense neural embeddings like BAAI/bge-small-en-v1.5
    (best for catching true paraphrases in real runs).
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

_ST_CACHE: dict[str, object] = {}


def embed_texts(
    texts: list[str],
    backend: str = "tfidf",
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> np.ndarray:
    """Return L2-normalized float32 embeddings of shape (len(texts), dim).

    Because vectors are L2-normalized, cosine similarity between row i and row j
    is simply the dot product: vectors[i] @ vectors[j].
    """
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    if backend == "sentence-transformers":
        if model_name not in _ST_CACHE:
            from sentence_transformers import SentenceTransformer

            _ST_CACHE[model_name] = SentenceTransformer(model_name)
        model = _ST_CACHE[model_name]
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    if backend == "tfidf":
        # Word + character n-grams help TF-IDF catch minor typos and wording tweaks.
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        try:
            mat = vec.fit_transform(texts)
        except ValueError:
            return np.zeros((len(texts), 1), dtype=np.float32)
        mat = normalize(mat, norm="l2", axis=1)
        return mat.toarray().astype(np.float32)

    raise ValueError(f"Unknown embedding backend: {backend}")


def embed_pair(
    texts_a: list[str],
    texts_b: list[str],
    backend: str = "tfidf",
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> tuple[np.ndarray, np.ndarray]:
    """Embed two lists in the same shared vector space (important for TF-IDF!)."""
    if not texts_a or not texts_b:
        dim = 1
        return np.zeros((len(texts_a), dim), dtype=np.float32), np.zeros(
            (len(texts_b), dim), dtype=np.float32
        )
    combined = embed_texts(texts_a + texts_b, backend=backend, model_name=model_name)
    return combined[: len(texts_a)], combined[len(texts_a) :]
