"""Set-based (Jaccard, Dice) and vector-based (Cosine) similarity measures from scratch."""

import math
from typing import Iterable, Sequence


def jaccard_similarity(set_a: Iterable[str], set_b: Iterable[str]) -> float:
    """
    Compute Jaccard similarity: |A ∩ B| / |A ∪ B|.
    Convention: if both sets are empty, return 1.0 (two identical empty sets).
    """
    a, b = set(set_a), set(set_b)
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union)


def dice_similarity(set_a: Iterable[str], set_b: Iterable[str]) -> float:
    """
    Compute Dice similarity: 2 * |A ∩ B| / (|A| + |B|).
    Convention: if both sets are empty, return 1.0 (two identical empty sets).
    """
    a, b = set(set_a), set(set_b)
    if not a and not b:
        return 1.0
    return (2.0 * len(a & b)) / (len(a) + len(b))


def dot_product(vec_x: Sequence[float], vec_y: Sequence[float]) -> float:
    """Compute the dot product X · Y of two equal-length vectors."""
    if len(vec_x) != len(vec_y):
        raise ValueError(f"Vector length mismatch: {len(vec_x)} vs {len(vec_y)}")
    return sum(x * y for x, y in zip(vec_x, vec_y))


def vector_norm(vec: Sequence[float]) -> float:
    """Compute the Euclidean (L2) norm ||X|| of a vector."""
    return math.sqrt(sum(x * x for x in vec))


def cosine_similarity(vec_x: Sequence[float], vec_y: Sequence[float]) -> float:
    """
    Compute cosine similarity: (X · Y) / (||X|| * ||Y||).
    Convention: return 0.0 if either or both vectors are zero vectors
    (direction is undefined for zero vectors; avoids division by zero).
    """
    norm_x = vector_norm(vec_x)
    norm_y = vector_norm(vec_y)
    if norm_x == 0.0 or norm_y == 0.0:
        return 0.0
    return dot_product(vec_x, vec_y) / (norm_x * norm_y)
