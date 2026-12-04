import unittest
from src.preprocessing import preprocess_corpus, preprocess_text
from src.vector_space_model import build_vocabulary, compute_df, compute_idf, build_tfidf_matrix, rank_vsm


class TestVectorSpaceModel(unittest.TestCase):
    def setUp(self):
        self.corpus = preprocess_corpus({
            "D1": "machine machine data",
            "D2": "information retrieval",
            "D3": "",
        })
        self.vocab = build_vocabulary(self.corpus)
        self.df = compute_df(self.corpus, self.vocab)
        self.idf = compute_idf(self.df, len(self.corpus))
        self.matrix = build_tfidf_matrix(self.corpus, self.vocab, self.idf)

    def test_repeated_term_increases_tf_weight(self):
        idx_machine = self.vocab.index("machine")
        idx_data = self.vocab.index("data")
        # Both have df=1, so same IDF; machine appears twice in D1
        self.assertAlmostEqual(self.matrix["D1"][idx_machine], 2 * self.matrix["D1"][idx_data])

    def test_unseen_query_term_scores_zero(self):
        _, scores = rank_vsm(preprocess_text("quantum"), self.matrix, self.vocab, self.idf)
        self.assertTrue(all(score == 0.0 for _, score in scores))

    def test_empty_document_scores_zero(self):
        _, scores = rank_vsm(preprocess_text("machine"), self.matrix, self.vocab, self.idf)
        score_map = dict(scores)
        self.assertEqual(score_map["D3"], 0.0)
