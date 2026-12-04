"""Okapi BM25 probabilistic retrieval model implemented from scratch."""

import math
from collections import Counter


def compute_corpus_statistics(tokenized_corpus: dict[str, list[str]]) -> dict:
    """Compute N, per-document lengths, avgdl, and document frequencies df(t)."""
    n_docs = len(tokenized_corpus)
    doc_lengths = {doc_id: len(tokens) for doc_id, tokens in tokenized_corpus.items()}
    avgdl = sum(doc_lengths.values()) / n_docs if n_docs > 0 else 0.0

    df = {}
    for tokens in tokenized_corpus.values():
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1

    return {
        "N": n_docs,
        "doc_lengths": doc_lengths,
        "avgdl": avgdl,
        "df": df,
    }


def bm25_idf(term: str, corpus_statistics: dict) -> float:
    """Compute IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))."""
    n_docs = corpus_statistics["N"]
    df_t = corpus_statistics["df"].get(term, 0)
    return math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))


def bm25_score(
    query_tokens: list[str],
    document_tokens: list[str],
    corpus_statistics: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """
    Compute BM25(d, q) from scratch.
    Convention for repeated query terms: each occurrence in query_tokens is summed.
    Unseen query terms have f(t, d) = 0 and contribute 0.0.
    """
    if not query_tokens or not document_tokens:
        return 0.0

    avgdl = corpus_statistics["avgdl"]
    if avgdl == 0.0:
        return 0.0

    doc_len = len(document_tokens)
    tf_counts = Counter(document_tokens)
    score = 0.0

    for term in query_tokens:
        f_td = tf_counts.get(term, 0)
        if f_td == 0:
            continue
        idf_t = bm25_idf(term, corpus_statistics)
        denom = f_td + k1 * (1.0 - b + b * (doc_len / avgdl))
        score += idf_t * (f_td * (k1 + 1.0)) / denom

    return score


def rank_bm25(
    query_tokens: list[str],
    tokenized_corpus: dict[str, list[str]],
    corpus_statistics: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """Rank all documents by BM25 score descending, breaking ties by doc_id ascending."""
    scores = [
        (doc_id, bm25_score(query_tokens, tokens, corpus_statistics, k1=k1, b=b))
        for doc_id, tokens in tokenized_corpus.items()
    ]
    scores.sort(key=lambda item: (-item[1], item[0]))
    return scores
