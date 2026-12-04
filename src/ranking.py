"""Ranking helpers and comparative multi-model evaluation utilities."""

from src.preprocessing import preprocess_text
from src.boolean_model import evaluate_boolean_query
from src.similarity import jaccard_similarity, dice_similarity
from src.vector_space_model import rank_vsm
from src.bm25 import rank_bm25


def rank_set_similarity(
    query_tokens: list[str],
    tokenized_corpus: dict[str, list[str]],
    metric_fn,
) -> list[tuple[str, float]]:
    """Rank documents using a set-based similarity function (Jaccard or Dice)."""
    q_set = set(query_tokens)
    scores = [
        (doc_id, metric_fn(q_set, set(tokens)))
        for doc_id, tokens in tokenized_corpus.items()
    ]
    scores.sort(key=lambda item: (-item[1], item[0]))
    return scores


def evaluate_all_models(
    query: str,
    tokenized_corpus: dict[str, list[str]],
    boolean_index: dict[str, set[str]],
    vocabulary: list[str],
    idf: dict[str, float],
    tfidf_matrix: dict[str, list[float]],
    bm25_stats: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict:
    """
    Evaluate a free-text query across Boolean (implicit AND), Jaccard, Dice,
    TF-IDF/Cosine, and BM25.
    """
    q_tokens = preprocess_text(query)
    boolean_expr = " AND ".join(q_tokens)
    universe = set(tokenized_corpus.keys())

    bool_matches, _ = evaluate_boolean_query(boolean_expr, boolean_index, universe)
    jaccard_rank = rank_set_similarity(q_tokens, tokenized_corpus, jaccard_similarity)
    dice_rank = rank_set_similarity(q_tokens, tokenized_corpus, dice_similarity)
    _, vsm_rank = rank_vsm(q_tokens, tfidf_matrix, vocabulary, idf)
    bm25_rank = rank_bm25(q_tokens, tokenized_corpus, bm25_stats, k1=k1, b=b)

    return {
        "query": query,
        "boolean_query": boolean_expr,
        "boolean": sorted(bool_matches),
        "jaccard": jaccard_rank,
        "dice": dice_rank,
        "vsm": vsm_rank,
        "bm25": bm25_rank,
    }
