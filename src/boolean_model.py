"""Boolean retrieval model with set operations and recursive-descent query parser."""

import re
from collections import defaultdict
from src.preprocessing import preprocess_text


def build_boolean_index(tokenized_corpus: dict[str, list[str]]) -> dict[str, set[str]]:
    """Build an inverted index mapping each term to the set of document IDs containing it."""
    index = defaultdict(set)
    for doc_id, tokens in tokenized_corpus.items():
        for token in set(tokens):
            index[token].add(doc_id)
    return dict(sorted(index.items()))


def op_and(set_a: set[str], set_b: set[str]) -> set[str]:
    return set_a & set_b


def op_or(set_a: set[str], set_b: set[str]) -> set[str]:
    return set_a | set_b


def op_not(set_a: set[str], universe: set[str]) -> set[str]:
    return universe - set_a


def tokenize_boolean_query(query: str) -> list[str]:
    """Split a Boolean query into parentheses, operators (AND/OR/NOT), and terms."""
    raw_tokens = re.findall(r"\(|\)|[A-Za-z0-9]+", query)
    tokens = []
    for tok in raw_tokens:
        upper = tok.upper()
        if upper in ("AND", "OR", "NOT") or tok in ("(", ")"):
            tokens.append(upper)
        else:
            cleaned = preprocess_text(tok)
            tokens.extend(cleaned)
    return tokens


def evaluate_boolean_query(
    query: str,
    inverted_index: dict[str, set[str]],
    universe: set[str],
    trace: bool = False,
) -> tuple[set[str], list[tuple[str, list[str]]]]:
    """
    Parse and evaluate a Boolean query supporting AND, OR, NOT, and parentheses.
    Operator precedence: parentheses > NOT > AND > OR.
    Returns (matching_doc_ids, trace_steps).
    """
    tokens = tokenize_boolean_query(query)
    if not tokens:
        return set(), []

    steps = []
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def consume(expected=None):
        nonlocal pos
        tok = peek()
        if expected is not None and tok != expected:
            raise ValueError(f"Expected '{expected}', got '{tok}' at position {pos}")
        pos += 1
        return tok

    def parse_or():
        left_set, left_expr = parse_and()
        while peek() == "OR":
            consume("OR")
            right_set, right_expr = parse_and()
            left_set = op_or(left_set, right_set)
            left_expr = f"({left_expr} OR {right_expr})"
            if trace:
                steps.append((left_expr, sorted(left_set)))
        return left_set, left_expr

    def parse_and():
        left_set, left_expr = parse_not()
        while peek() == "AND":
            consume("AND")
            right_set, right_expr = parse_not()
            left_set = op_and(left_set, right_set)
            left_expr = f"({left_expr} AND {right_expr})"
            if trace:
                steps.append((left_expr, sorted(left_set)))
        return left_set, left_expr

    def parse_not():
        if peek() == "NOT":
            consume("NOT")
            operand_set, operand_expr = parse_not()
            result_set = op_not(operand_set, universe)
            expr = f"(NOT {operand_expr})"
            if trace:
                steps.append((expr, sorted(result_set)))
            return result_set, expr
        return parse_primary()

    def parse_primary():
        tok = peek()
        if tok == "(":
            consume("(")
            res_set, expr = parse_or()
            consume(")")
            return res_set, expr
        if tok is None or tok in ("AND", "OR", ")"):
            raise ValueError(f"Unexpected token '{tok}' at position {pos}")
        term = consume()
        res_set = set(inverted_index.get(term, set()))
        if trace:
            steps.append((term, sorted(res_set)))
        return res_set, term

    final_set, _ = parse_or()
    if pos != len(tokens):
        raise ValueError(f"Unexpected trailing token '{tokens[pos]}' at position {pos}")
    return final_set, steps
