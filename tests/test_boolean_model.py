import unittest
from src.preprocessing import preprocess_corpus
from src.boolean_model import build_boolean_index, evaluate_boolean_query


class TestBooleanModel(unittest.TestCase):
    def setUp(self):
        self.corpus = preprocess_corpus({
            "D1": "machine learning data",
            "D2": "information retrieval systems",
            "D3": "machine learning retrieval",
            "D4": "",  # empty document edge case
        })
        self.index = build_boolean_index(self.corpus)
        self.universe = set(self.corpus.keys())

    def test_and_or_not_parentheses(self):
        res, _ = evaluate_boolean_query("(machine OR information) AND retrieval", self.index, self.universe)
        self.assertEqual(res, {"D2", "D3"})

    def test_not_uses_full_universe(self):
        res, _ = evaluate_boolean_query("NOT machine", self.index, self.universe)
        self.assertEqual(res, {"D2", "D4"})

    def test_unseen_term_returns_empty(self):
        res, _ = evaluate_boolean_query("blockchain AND machine", self.index, self.universe)
        self.assertEqual(res, set())

    def test_empty_query(self):
        res, _ = evaluate_boolean_query("", self.index, self.universe)
        self.assertEqual(res, set())
