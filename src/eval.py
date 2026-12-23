"""
Evaluation metrics for Retrieval Quality, Answer Quality, Efficiency
"""

import re
import string

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

# import evaluate


# TODO Efficiency could be optimze by merging the common computation parts and using Numpy API
class RetrievalEvaluator:

    def __init__(self):
        pass

    def recall_at_k(self, retrieved: list, relevant: list, k: int) -> float:
        """
        Compute recall at k for a set of retrieved documents.
        """
        retrieved = retrieved[:k]
        relevant = set(relevant)
        retrieved = set(retrieved)
        return len(retrieved & relevant) / len(relevant) if relevant else 0.0

    def precision_at_k(self, retrieved: list, relevant: list, k: int) -> float:
        """
        Compute precision at k for a set of retrieved documents.
        """
        retrieved = retrieved[:k]
        relevant = set(relevant)
        retrieved = set(retrieved)
        return len(retrieved & relevant) / len(retrieved) if retrieved else 0.0

    def f1_score(self, retrieved: list, relevant: list, k: int) -> float:
        """
        Compute F1 score at k for a set of retrieved documents.
        """
        p = self.precision_at_k(retrieved, relevant, k)
        r = self.recall_at_k(retrieved, relevant, k)
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def mrr_at_k(self, retrieved: list, relevant: list, k: int) -> float:
        """
        Compute Mean Reciprocal Rank (MRR) at k for a set of retrieved documents.
        """
        retrieved = retrieved[:k]
        relevant = set(relevant)
        for i, doc in enumerate(retrieved):
            if doc in relevant:
                return 1 / (i + 1)
        return 0.0

    def ndcg_at_k(self, retrieved: list, relevant: list, k: int) -> float:
        """
        Compute Normalized Discounted Cumulative Gain (NDCG) at k for a set of retrieved documents.

        TODO implement a version that inputs are similarity scores. But it seems like the similarity scores
        and ground true rank need to be the same documents.
        """
        retrieved = retrieved[:k]
        relevant = set(relevant)
        dcg = sum(
            1 / np.log2(i + 2) for i, doc in enumerate(retrieved) if doc in relevant
        )
        idcg = sum(1 / np.log2(i + 2) for i in range(len(relevant)))
        return dcg / idcg if idcg > 0 else 0.0

    def evaluate(self, retrieved, relevant, k):
        """
        Evaluate retrieval performance using various metrics.
        """
        metrics = {
            f"Recall@{k}": self.recall_at_k(retrieved, relevant, k),
            f"Precision@{k}": self.precision_at_k(retrieved, relevant, k),
            # "F1@{k}": self.f1_score(retrieved, relevant, k),
            f"MRR@{k}": self.mrr_at_k(retrieved, relevant, k),
            f"NDCG@{k}": self.ndcg_at_k(retrieved, relevant, k),
        }
        return metrics


class AnswerEvaluator:

    def __init__(self):

        # https://huggingface.co/spaces/evaluate-metric/exact_match
        # https://huggingface.co/spaces/evaluate-metric/rouge

        # self.exact_match_metric = evaluate.load("exact_match")
        # self.rouge_metric = evaluate.load("rouge")

        self.rouge_metric = RougeScorer(rouge_types=["rougeL"], use_stemmer=False)

        self.reg_remove_punct = re.compile(f"[{re.escape(string.punctuation)}]")
        self.reg_remove_articles = re.compile(r"\b(a|an|the)\b")
        self.reg_remove_extra_space = re.compile(r"\s+")

        self.idontknow_str = self.normalize_ans("I don't know.")

    def normalize_ans(self, ans: str) -> str:
        """Only for exact match"""
        ans = ans.lower()
        ans = self.reg_remove_punct.sub(" ", ans)
        ans = self.reg_remove_articles.sub("", ans)
        ans = self.reg_remove_extra_space.sub(" ", ans)
        ans = ans.strip()
        return ans

    def evaluate(self, cands: list[str], refs: list[str], k: int = 1):
        """
        Evaluate answer performance using various metrics.
        """

        # TODO consider whether RAG can output multiple answer, i.e. become something like pass@k2
        # this will affect the definition of xxx@k
        # now, only 1 answer is allowed. k means the number of documents.
        assert len(cands) == 1

        cands = cands[:k]
        tmpcands = [self.normalize_ans(cand) for cand in cands]
        tmprefs = [self.normalize_ans(ref) for ref in refs]

        em_score = 1 if any(cand in tmprefs for cand in tmpcands) else 0
        idknow_score = 1 if self.idontknow_str in tmpcands else 0

        if em_score == 1:
            rouge_score = 1
        else:
            # TODO could further speedup by tokenizing all strings.
            rouge_scores = []
            for cand in cands:
                tmp_rouge_scores = []
                for ref in refs:
                    rouge_score = self.rouge_metric.score(cand, ref)["rougeL"].fmeasure
                    tmp_rouge_scores.append(rouge_score)
                    if rouge_score == 1:
                        break

                tmpmax = max(tmp_rouge_scores)
                rouge_scores.append(tmpmax)
                if tmpmax == 1:
                    break

            rouge_score = max(rouge_scores)

        results = {
            f"EM@{k}": em_score,
            f"ROUGE-L@{k}": rouge_score,
            f"IDK@{k}": idknow_score,
        }

        return results


if __name__ == "__main__":
    # test
    retr_evaluator = RetrievalEvaluator()
    retr_doc_ids = [1, 2, 3, 4, 5]
    rel_doc_ids = [2, 3, 4]

    print(retr_evaluator.evaluate(retr_doc_ids, rel_doc_ids, k=2))
    print(retr_evaluator.evaluate(retr_doc_ids, rel_doc_ids, k=5))

    ans_evaluator = AnswerEvaluator()
    # cands = ["This is a test answer.", "answer.", " another test answer"]
    cands = ["This is a test answer.", " another test answer", "I don't know."]
    refs = ["This is the reference answer.", "answer."]
    print(ans_evaluator.evaluate(cands, refs))
