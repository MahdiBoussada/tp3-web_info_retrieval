import unittest
from src.preprocessing import preprocess_corpus, preprocess_text
from src.bm25 import compute_corpus_statistics, bm25_score, rank_bm25


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.corpus = preprocess_corpus({
            "D1": "machine learning data",
            "D2": "machine machine machine learning data extra extra extra",
            "D3": "information retrieval systems",
            "D4": "",
        })
        self.stats = compute_corpus_statistics(self.corpus)

    def test_unseen_and_empty_inputs(self):
        self.assertEqual(bm25_score(["unseen"], self.corpus["D1"], self.stats), 0.0)
        self.assertEqual(bm25_score(["machine"], self.corpus["D4"], self.stats), 0.0)
        self.assertEqual(bm25_score([], self.corpus["D1"], self.stats), 0.0)

    def test_b_controls_length_penalty(self):
        # D2 is longer than avgdl; increasing b from 0 to 1 reduces D2's score
        s_b0 = bm25_score(["learning"], self.corpus["D2"], self.stats, k1=1.5, b=0.0)
        s_b1 = bm25_score(["learning"], self.corpus["D2"], self.stats, k1=1.5, b=1.0)
        self.assertGreater(s_b0, s_b1)

    def test_k1_controls_tf_saturation(self):
        # With repeated term 'machine' (tf=3 in D2), higher k1 gives higher TF boost
        s_k05 = bm25_score(["machine"], self.corpus["D2"], self.stats, k1=0.5, b=0.0)
        s_k20 = bm25_score(["machine"], self.corpus["D2"], self.stats, k1=2.0, b=0.0)
        self.assertGreater(s_k20, s_k05)

    def test_repeated_query_terms_summed_consistently(self):
        single = bm25_score(["machine"], self.corpus["D1"], self.stats)
        double = bm25_score(["machine", "machine"], self.corpus["D1"], self.stats)
        self.assertAlmostEqual(double, 2 * single)

    def test_ranking_order(self):
        ranked = rank_bm25(preprocess_text("information retrieval"), self.corpus, self.stats)
        self.assertEqual(ranked[0][0], "D3")
