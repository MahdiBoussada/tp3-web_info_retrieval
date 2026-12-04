import unittest
from src.similarity import jaccard_similarity, dice_similarity, dot_product, vector_norm, cosine_similarity


class TestSimilarity(unittest.TestCase):
    def test_hand_calculated_jaccard_and_dice(self):
        a = {"machine", "learning", "data"}
        b = {"machine", "retrieval", "data"}
        self.assertAlmostEqual(jaccard_similarity(a, b), 0.5)
        self.assertAlmostEqual(dice_similarity(a, b), 2 / 3)

    def test_empty_sets_convention(self):
        self.assertEqual(jaccard_similarity(set(), set()), 1.0)
        self.assertEqual(dice_similarity(set(), set()), 1.0)
        self.assertEqual(jaccard_similarity({"a"}, set()), 0.0)
        self.assertEqual(dice_similarity({"a"}, set()), 0.0)

    def test_hand_calculated_cosine(self):
        x, y = [1, 1, 0], [1, 0, 1]
        self.assertEqual(dot_product(x, y), 1)
        self.assertAlmostEqual(vector_norm(x), 2 ** 0.5)
        self.assertAlmostEqual(cosine_similarity(x, y), 0.5)

    def test_zero_vectors(self):
        self.assertEqual(cosine_similarity([0, 0, 0], [1, 2, 3]), 0.0)
        self.assertEqual(cosine_similarity([0, 0, 0], [0, 0, 0]), 0.0)
