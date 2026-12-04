"""Vector Space Model (TF-IDF + Cosine Similarity) implemented from scratch."""

import math
from collections import Counter
from src.similarity import cosine_similarity


def build_vocabulary(tokenized_corpus: dict[str, list[str]]) -> list[str]:
    """Extract a stable, alphabetically sorted vocabulary from tokenized documents."""
    vocab = set()
    for tokens in tokenized_corpus.values():
        vocab.update(tokens)
    return sorted(vocab)


def compute_df(tokenized_corpus: dict[str, list[str]], vocabulary: list[str]) -> dict[str, int]:
    """Compute document frequency df(t) for every term in the vocabulary."""
    df = {term: 0 for term in vocabulary}
    for tokens in tokenized_corpus.values():
        unique_terms = set(tokens)
        for term in unique_terms:
            if term in df:
                df[term] += 1
    return df


def compute_idf(df: dict[str, int], n_docs: int) -> dict[str, float]:
    """
    Compute IDF(t) = ln(N / df(t)) using the natural logarithm.
    Returns 0.0 defensively if df(t) == 0.
    """
    return {
        term: (math.log(n_docs / freq) if freq > 0 else 0.0)
        for term, freq in df.items()
    }


def vectorize_tfidf(
    tokens: list[str], vocabulary: list[str], idf: dict[str, float]
) -> list[float]:
    """Transform a token list (document or query) into a TF-IDF vector using raw TF."""
    counts = Counter(tokens)
    return [counts.get(term, 0) * idf[term] for term in vocabulary]


def build_tfidf_matrix(
    tokenized_corpus: dict[str, list[str]],
    vocabulary: list[str],
    idf: dict[str, float],
) -> dict[str, list[float]]:
    """Build the document-term TF-IDF matrix aligned to the fixed vocabulary."""
    return {
        doc_id: vectorize_tfidf(tokens, vocabulary, idf)
        for doc_id, tokens in tokenized_corpus.items()
    }


def rank_vsm(
    query_tokens: list[str],
    tfidf_matrix: dict[str, list[float]],
    vocabulary: list[str],
    idf: dict[str, float],
) -> tuple[list[float], list[tuple[str, float]]]:
    """
    Compute query TF-IDF vector and cosine similarity against all documents.
    Deterministic tie-breaking: descending score, then ascending doc_id.
    """
    query_vec = vectorize_tfidf(query_tokens, vocabulary, idf)
    scores = [
        (doc_id, cosine_similarity(query_vec, doc_vec))
        for doc_id, doc_vec in tfidf_matrix.items()
    ]
    scores.sort(key=lambda item: (-item[1], item[0]))
    return query_vec, scores
