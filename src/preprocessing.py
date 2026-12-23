import logging
import random
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from tqdm import tqdm

from config import Config
from rag_model import ClassicRagModel, RagModel
from rag_retriever import RagRetriever, get_retriever
from util import divide_into_three

NUM_PROC = Config.NUM_PROCESSORS


class Preprocessor(ABC):

    def __init__(
        self, name: str = None, seed=42, metric: str = None, max_num_docs=10, **kwargs
    ):
        self.name = name
        self.seed = seed
        self.metric = metric
        self.max_num_docs = max_num_docs

    @abstractmethod
    def preprocess(
        self, data: Dataset, full_docs: Sequence[dict], model: RagModel = None
    ) -> Dataset:
        pass


class DPRPreprocessor(Preprocessor):

    def __init__(
        self, name: str = "dpr", seed=42, metric: str = "dot", max_num_docs=10, **kwargs
    ):
        super().__init__(name, seed, metric, max_num_docs, **kwargs)

    def preprocess(
        self,
        data: Dataset,
        full_docs: Sequence[dict],
        model: RagModel = None,
    ) -> Dataset:
        """
        In DPR, negative documents are sampled from the corpus, and can be of three types:
        1. Random: any random passage from the corpus;
        2. BM25: top passages returned by BM25 which don't contain the answer but match question tokens heavily;
            However, we **cannot determine whether the BM25 retrieved documents contain the answer** without labeling.
        3. Gold: positive passages paired with other questions which appear in the training set.

        DPR claims that one positive, multiple gold passages from the same mini-batch,
        and one BM25 negative passage perform the best. And the Gold is within the same batch to speed up training.
        """

        df = data.to_pandas()

        bm25_retriever = get_retriever(name="bm25")
        bm25_retriever.build_index(full_docs)

        # Retrieve top_k documents using BM25
        # If the first document is the positive document, use the second one
        max_gold_doc_num = df["documents"].transform(len).max()
        ls_nn_docs, _ = bm25_retriever.retrieve(
            df["question"].to_list(),
            n_neighbors=max_gold_doc_num + 1,
            num_proc=NUM_PROC,
        )
        df["bm25_docs"] = ls_nn_docs.tolist()

        other_gold_docs = df["documents"].transform(lambda l: l[0]).to_numpy()
        other_golddoc_idxs = np.arange(len(other_gold_docs))
        rng = np.random.default_rng(self.seed)

        def _select_docs(ser: pd.Series):
            pos_doc = ser["documents"][0]
            gold_ids = [d["id"] for d in ser["documents"]]

            bm25doc = None
            for doc in ser["bm25_docs"]:
                if doc["id"] not in gold_ids:
                    bm25doc = doc
                    break

            # sample to get the gold of other question
            # when n_doc is too small, this might not filled up to max_num_docs
            sorted_docs = [pos_doc, bm25doc]
            seen_ids = gold_ids + [pos_doc["id"], bm25doc["id"]]
            tmpsize = min(self.max_num_docs + len(seen_ids), len(other_golddoc_idxs))
            sample_idxs = rng.choice(other_golddoc_idxs, size=tmpsize, replace=False)
            for idx in sample_idxs:
                doc = other_gold_docs[idx]
                if doc["id"] not in seen_ids:
                    sorted_docs.append(doc)
                    seen_ids.append(doc["id"])
                    if len(sorted_docs) >= self.max_num_docs:
                        break

            return sorted_docs

        df["docs4trainemb"] = df.apply(_select_docs, axis=1)
        df["query"] = df["question"]

        return Dataset.from_pandas(
            df[["question", "query", "docs4trainemb", "answers"]]
        )


class ContrieverPreprocessor(Preprocessor):

    def __init__(
        self,
        name: str = "contriever",
        seed=42,
        metric: str = "dot",
        max_num_docs=10,
        **kwargs,
    ):
        super().__init__(name, seed, metric, max_num_docs, **kwargs)

    def preprocess(
        self,
        data: Dataset,
        full_docs: Sequence[dict],
        model: RagModel = None,
    ) -> Dataset:

        # the query is the document, and the postive is its augmented document
        # augmentation could be random crop, word mask, word replace, word delete, word shuffle
        # default way is random crop + word delete
        # TODO support more augmentation methods and their combinations, and compare their performance
        # https://github.com/facebookresearch/contriever/blob/main/src/data.py#L98
        # https://github.com/facebookresearch/contriever/blob/main/example_scripts/contriever.sh#L25
        # negative are sampled from other documents

        def _aug_doc(
            doc: dict[str, str], tokenizer=model.retriever.doc_tokenizer
        ) -> dict[str, str]:

            for key in ["title", "text"]:
                aug_text = doc[key]
                token = tokenizer.encode(
                    aug_text, add_special_tokens=False, return_tensors="pt"
                )[0]
                token = self.randomcrop(token)
                token = self.deleteword(token)
                aug_text = tokenizer.decode(token, skip_special_tokens=True)
            return {"id": doc["id"], "title": doc["title"], "text": aug_text}

        def _f(d):
            return d["title"] + "\n" + d["text"]

        df = data.to_pandas()
        df["query"] = df["documents"].transform(lambda l: _f(_aug_doc(l[0])))

        other_gold_docs = df["documents"].transform(lambda l: l[0]).to_numpy()
        other_golddoc_idxs = np.arange(len(other_gold_docs))
        rng = np.random.default_rng(self.seed)

        def _select_docs(ser: pd.Series):
            pos_doc = _aug_doc(ser["documents"][0])

            # sample num_gold
            sorted_docs = [pos_doc]
            # seen_ids = [pos_doc["id"]]
            seen_ids = [doc["id"] for doc in ser["documents"]]
            tmpsize = min(self.max_num_docs + len(seen_ids), len(other_gold_docs))
            sample_idxs = rng.choice(other_golddoc_idxs, size=tmpsize, replace=False)
            for idx in sample_idxs:
                doc = other_gold_docs[idx]
                if doc["id"] not in seen_ids:
                    sorted_docs.append(doc)
                    seen_ids.append(doc["id"])
                    if len(sorted_docs) >= self.max_num_docs:
                        break

            return sorted_docs

        df["docs4trainemb"] = df.apply(_select_docs, axis=1)

        return Dataset.from_pandas(
            df[["question", "query", "docs4trainemb", "answers"]]
        )

    def randomcrop(self, x: torch.Tensor, ratio_min=0.1, ratio_max=0.5):
        ratio = random.uniform(ratio_min, ratio_max)
        length = int(len(x) * ratio)
        start = random.randint(0, len(x) - length)
        end = start + length
        crop = x[start:end].clone()
        return crop

    def deleteword(self, x: torch.Tensor, p=0.1):
        mask = np.random.rand(len(x))
        x = torch.tensor([e for e, m in zip(x, mask) if m > p])
        return x


class JBRClassicPreprocessor(Preprocessor):

    def __init__(
        self,
        name: str = "jbr_classic",
        seed=42,
        metric: str = "dot",
        max_num_docs=10,
        **kwargs,
    ):
        super().__init__(name, seed, metric, max_num_docs, **kwargs)

    @torch.inference_mode()
    def preprocess(
        self,
        data: Dataset,
        full_docs: Sequence[dict],
        model: ClassicRagModel = None,
    ) -> Dataset:
        # TODO implement JBR preprocessor
        # postive docs, relavant docs, negative docs
        n_pos, n_rel, n_neg = divide_into_three(self.max_num_docs)

        df = data.to_pandas()

        bm25_retriever = get_retriever(name="bm25")
        bm25_retriever.build_index(full_docs)

        # Retrieve top_k documents using BM25
        # If the first document is the positive document, use the second one
        max_gold_doc_num = df["documents"].transform(len).max()
        ls_nn_docs, _ = bm25_retriever.retrieve(
            df["question"].to_list(),
            n_neighbors=max_gold_doc_num + n_rel,
            num_proc=NUM_PROC,
        )
        df["bm25_docs"] = ls_nn_docs.tolist()

        all_doc_idxs = np.arange(len(full_docs))
        rng = np.random.default_rng(self.seed)

        def _select_docs(ser: pd.Series):

            final_docs = ser["documents"][:n_pos].tolist()
            seen_ids = set(d["id"] for d in ser["documents"])
            for doc in ser["bm25_docs"]:
                if doc["id"] not in seen_ids:
                    final_docs.append(doc)
                    seen_ids.add(doc["id"])
                    if len(final_docs) >= n_pos + n_rel:
                        break

            # sample to get ir-relevant docs
            # when n_doc is too small, this might not filled up to max_num_docs
            seen_ids.update(doc["id"] for doc in ser["bm25_docs"])
            tmpsize = min(self.max_num_docs + len(seen_ids), len(all_doc_idxs))
            sample_idxs = rng.choice(all_doc_idxs, size=tmpsize, replace=False)
            for idx in sample_idxs:
                doc = full_docs[idx]
                if doc["id"] not in seen_ids:
                    final_docs.append(doc)
                    seen_ids.add(doc["id"])
                    if len(final_docs) >= self.max_num_docs:
                        break

            return final_docs

        df["docs4trainemb"] = df.apply(_select_docs, axis=1)
        # df["doc_scores"] = [[] for _ in range(len(df))]

        truncted_ans_count = 0
        ls_sorted_docs = []
        ls_sorted_scores = []
        for _, instance in tqdm(
            df.iterrows(), desc="sort_doc_by_joint_score", total=len(df)
        ):
            question: str = instance["question"]
            documents: list[dict[str, str]] = instance["docs4trainemb"]
            bestanswer: str = instance["answers"][0]
            if len(bestanswer) > 400:
                # some long answers will lead to GPU out of memory
                bestanswer = bestanswer[:400] + "..."
                truncted_ans_count += 1

            proba_product = self.calc_joint_score(
                question=question,
                documents=documents,
                answer=bestanswer,
                model=model,
            )

            # sort documents by the product of document and answer probabilities
            # larger product means more relevant document
            # TODO could be optimized since this one seems like copy
            # we can only use index to indicate documents
            sorted_pairs = sorted(
                zip(proba_product.tolist(), documents),
                key=lambda x: x[0],
                reverse=True,
            )
            sorted_scores, sorted_docs = zip(*sorted_pairs)  # These are now tuples
            ls_sorted_docs.append(sorted_docs)
            ls_sorted_scores.append(sorted_scores)

        df["docs4trainemb"] = ls_sorted_docs
        df["doc_scores"] = ls_sorted_scores

        if truncted_ans_count > 0:
            logging.warning(
                "Truncated %s answers to 400 characters to avoid GPU OOM.",
                truncted_ans_count,
            )

        df["query"] = df["question"]

        return Dataset.from_pandas(
            df[["question", "query", "docs4trainemb", "answers", "doc_scores"]]
        )

    def calc_joint_score(
        self,
        question: str,
        documents: Sequence[dict[str, str]],
        answer: str,
        model: ClassicRagModel,
        sim_scores=None,
    ):
        ls_docproba_given_ques = model.relv_model.calc_docproba_given_ques(
            questions=[question],
            ls_docs=[documents],
            sim_scores=sim_scores,
        )[0].cpu()

        # (n_docs,)
        inputs = model.generator.prep_inputs(
            questions=[question] * len(documents),
            documents=documents,
        ).to(model.generator.generator.device)

        ls_ansproba_given_quesanddoc = model.generator.calc_ansproba_givenctx(
            inputs, answer
        ).cpu()

        # element-wise product
        proba_product = ls_docproba_given_ques * ls_ansproba_given_quesanddoc
        return proba_product


class JBRVanillaPreprocessor(Preprocessor):

    def __init__(
        self,
        name: str = "jbr_vanilla",
        seed=42,
        metric: str = "dot",
        max_num_docs=10,
        **kwargs,
    ):
        super().__init__(name, seed, metric, max_num_docs, **kwargs)

    @torch.inference_mode()
    def preprocess(
        self,
        data: Dataset,
        full_docs: Sequence[dict],
        model: RagModel = None,
    ) -> Dataset:
        # postive docs, relavant docs, negative docs
        n_pos, n_rel, n_neg = divide_into_three(self.max_num_docs)

        df = data.to_pandas()

        bm25_retriever = get_retriever(name="bm25")
        bm25_retriever.build_index(full_docs)

        # Retrieve top_k documents using BM25
        # If the first document is the positive document, use the second one
        max_gold_doc_num = df["documents"].transform(len).max()
        ls_nn_docs, _ = bm25_retriever.retrieve(
            df["question"].to_list(),
            n_neighbors=max_gold_doc_num + n_rel,
            num_proc=NUM_PROC,
        )
        df["bm25_docs"] = ls_nn_docs.tolist()

        all_doc_idxs = np.arange(len(full_docs))
        rng = np.random.default_rng(self.seed)

        def _select_docs(ser: pd.Series):

            final_docs = ser["documents"][:n_pos].tolist()
            seen_ids = set(d["id"] for d in ser["documents"])
            for doc in ser["bm25_docs"]:
                if doc["id"] not in seen_ids:
                    final_docs.append(doc)
                    seen_ids.add(doc["id"])
                    if len(final_docs) >= n_pos + n_rel:
                        break

            # sample to get ir-relevant docs
            # when n_doc is too small, this might not filled up to max_num_docs
            seen_ids.update(doc["id"] for doc in ser["bm25_docs"])
            tmpsize = min(self.max_num_docs + len(seen_ids), len(all_doc_idxs))
            sample_idxs = rng.choice(all_doc_idxs, size=tmpsize, replace=False)
            for idx in sample_idxs:
                doc = full_docs[idx]
                if doc["id"] not in seen_ids:
                    final_docs.append(doc)
                    seen_ids.add(doc["id"])
                    if len(final_docs) >= self.max_num_docs:
                        break

            return final_docs

        df["docs4trainemb"] = df.apply(_select_docs, axis=1)
        # df["doc_scores"] = [[] for _ in range(len(df))]

        truncted_ans_count = 0
        ls_sorted_docs = []
        ls_sorted_scores = []
        for _, instance in tqdm(
            df.iterrows(), desc="sort_doc_by_joint_score", total=len(df)
        ):
            question: str = instance["question"]
            documents: list[dict[str, str]] = instance["docs4trainemb"]
            bestanswer: str = instance["answers"][0]
            if len(bestanswer) > 400:
                # some long answers will lead to GPU out of memory
                bestanswer = bestanswer[:400] + "..."
                truncted_ans_count += 1

            # (n_docs,)
            proba_product = self.calc_joint_score(
                question=question,
                documents=documents,
                answer=bestanswer,
                model=model,
            ).cpu()

            # sort documents by the product of document and answer probabilities
            # larger product means more relevant document
            # TODO could be optimized since this one seems like copy
            # we can only use index to indicate documents
            sorted_pairs = sorted(
                zip(proba_product.tolist(), documents),
                key=lambda x: x[0],
                reverse=True,
            )
            sorted_scores, sorted_docs = zip(*sorted_pairs)  # These are now tuples
            ls_sorted_docs.append(sorted_docs)
            ls_sorted_scores.append(sorted_scores)

        df["docs4trainemb"] = ls_sorted_docs
        df["doc_scores"] = ls_sorted_scores

        if truncted_ans_count > 0:
            logging.warning(
                "Truncated %s answers to 400 characters to avoid GPU OOM.",
                truncted_ans_count,
            )

        df["query"] = df["question"]

        return Dataset.from_pandas(
            df[["question", "query", "docs4trainemb", "answers", "doc_scores"]]
        )

    def calc_joint_score(
        self,
        question: str,
        documents: Sequence[dict[str, str]],
        answer: str,
        model: ClassicRagModel,
    ):
        # (n_docs,)
        inputs = model.generator.prep_inputs_combdocs(
            questions=[question],
            ls_docs=[documents],
        ).to(model.generator.generator.device)

        # this is the different part from JBRClassicPreprocessor, which calculate answer probability given question and all documents, instead of each document independently
        ls_docproba_given_quesdocs = model.relv_model.calc_docproba_given_quesdocs(
            questions=[question],
            ls_docs=[documents],
            docsets=[documents],
        )[0].cpu()

        # (n_docs,)
        ques_with_docs = (
            question
            + "\nExisting documents:\n"
            + "\n".join([doc["title"] + "\n" + doc["text"][:50] for doc in documents])
        )

        inputs = model.generator.prep_inputs(
            questions=[ques_with_docs] * len(documents),
            documents=documents,
        ).to(model.generator.generator.device)

        ls_ansproba_given_quesanddocanddocs = model.generator.calc_ansproba_givenctx(
            inputs, answer
        ).cpu()

        # element-wise product
        proba_product = ls_docproba_given_quesdocs * ls_ansproba_given_quesanddocanddocs
        return proba_product


class REPLUGPreprocessor(Preprocessor):

    def __init__(
        self,
        name: str = "replug",
        seed=42,
        metric: str = "dot",
        max_num_docs=10,
        **kwargs,
    ):
        super().__init__(name, seed, metric, max_num_docs, **kwargs)

    def preprocess(
        self,
        data: Dataset,
        full_docs: Sequence[dict],
        model: ClassicRagModel = None,
    ) -> Dataset:
        # raw REPLUG don't need pre-defined documents
        # however, it's too slow for training, since it require n_epoch*n_ques*n_doc_per_ques, p(a|d,q)
        def _f(example: dict):
            example["query"] = example["question"]
            example["docs4trainemb"] = []
            return example

        data = data.map(_f)
        return data.select_columns(["question", "query", "docs4trainemb", "answers"])


class REPLUG_S_Preprocessor(Preprocessor):

    def __init__(
        self,
        name: str = "replug_s",
        seed=42,
        metric: str = "dot",
        max_num_docs=10,
        **kwargs,
    ):
        super().__init__(name, seed, metric, max_num_docs, **kwargs)

    @torch.inference_mode()
    def preprocess(
        self,
        data: Dataset,
        full_docs: Sequence[dict],
        model: RagModel = None,
    ) -> Dataset:
        # REPLUG simplied for speed
        # Only preprocess at the begining stead of every epoch, by sorting documents according to the answer probability given question and document, p(a|d,q).
        retriever = model.retriever
        retriever.build_index(full_docs)
        logging.info("REPLUG_s build_index done")

        df = data.to_pandas()
        # df["docs4trainemb"] = ls_nn_docs.tolist()
        df["doc_scores"] = [[] for _ in range(len(df))]

        truncted_ans_count = 0
        ls_sorted_docs = []
        ls_sorted_scores = []
        for _, instance in tqdm(
            df.iterrows(), desc="sort_doc_by_gen_score", total=len(df)
        ):
            question: str = instance["question"]
            # documents: list[dict[str, str]] = instance["docs4trainemb"]
            ls_nn_docs, _ = retriever.retrieve(
                [question], n_neighbors=self.max_num_docs, num_proc=NUM_PROC
            )
            documents = ls_nn_docs[0]
            bestanswer: str = instance["answers"][0]
            if len(bestanswer) > 400:
                # some long answers will lead to GPU out of memory
                bestanswer = bestanswer[:400] + "..."
                truncted_ans_count += 1

            # (n_docs,)
            inputs = model.generator.prep_inputs(
                questions=[question] * len(documents),
                documents=documents,
            ).to(model.generator.generator.device)

            ls_ansproba_given_quesanddoc = model.generator.calc_ansproba_givenctx(
                inputs, bestanswer
            ).cpu()

            # sort documents by the product of document and answer probabilities
            # larger product means more relevant document
            # TODO could be optimized since this one seems like copy
            # we can only use index to indicate documents
            sorted_pairs = sorted(
                zip(ls_ansproba_given_quesanddoc.tolist(), documents),
                key=lambda x: x[0],
                reverse=True,
            )
            sorted_scores, sorted_docs = zip(*sorted_pairs)  # These are now tuples
            ls_sorted_docs.append(list(sorted_docs))
            ls_sorted_scores.append(list(sorted_scores))

        df["docs4trainemb"] = ls_sorted_docs
        df["doc_scores"] = ls_sorted_scores
        df["query"] = df["question"]

        if truncted_ans_count > 0:
            logging.warning(
                "Truncated %s answers to 400 characters to avoid GPU OOM.",
                truncted_ans_count,
            )

        return Dataset.from_pandas(
            df[["question", "query", "docs4trainemb", "answers", "doc_scores"]]
        )


PREPROCESSOR_REGISTRY = {
    "dpr": DPRPreprocessor,
    "contriever": ContrieverPreprocessor,
    "jbr_vanilla": JBRVanillaPreprocessor,
    "replug": REPLUGPreprocessor,
    "replug_s": REPLUG_S_Preprocessor,
}


def get_preprocessor(
    name: str, seed: int = 42, metric: str = "dot", max_num_docs=10, **kwargs
) -> Preprocessor:
    if name not in PREPROCESSOR_REGISTRY:
        raise ValueError(f"Preprocessor {name} not found.")
    return PREPROCESSOR_REGISTRY[name](
        seed=seed, metric=metric, max_num_docs=max_num_docs, **kwargs
    )
