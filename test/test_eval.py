import os
import sys
import unittest
from pathlib import Path

current_file = Path(__file__).resolve()
root_dir = current_file.parent.parent
sys.path.extend(
    [
        os.path.join(root_dir, "src"),
    ]
)

from eval import RetrievalEvaluator, AnswerEvaluator


class TestRetrievalEvaluator(unittest.TestCase):

    def setUp(self):
        self.retrieved = [1, 2, 3]
        self.relevant = [2, 3]
        self.evaluator = RetrievalEvaluator()

    def test_precision_at_k(self):

        for k, ans in [(1, 0), (2, 0.5), (3, 2 / 3)]:
            result = self.evaluator.precision_at_k(
                retrieved=self.retrieved, relevant=self.relevant, k=k
            )
            self.assertEqual(result, ans)

    def test_recall_at_k(self):

        for k, ans in [(1, 0), (2, 1 / 2), (3, 1)]:
            result = self.evaluator.recall_at_k(
                retrieved=self.retrieved, relevant=self.relevant, k=k
            )
            self.assertEqual(result, ans)

    def test_mrr_at_k(self):

        for k, ans in [(1, 0), (2, 1 / 2), (3, 1 / 2)]:
            result = self.evaluator.mrr_at_k(
                retrieved=self.retrieved, relevant=self.relevant, k=k
            )
            self.assertEqual(result, ans)

    # def test_ndcg_at_k(self):

    #     for k, ans in [(1, 0), (2, 1), (3, 1)]:
    #         result = self.evaluator.ndcg_at_k(
    #             retrieved=self.retrieved, relevant=self.relevant, k=k
    #         )
    #         self.assertEqual(result, ans)


if __name__ == "__main__":
    unittest.main()
