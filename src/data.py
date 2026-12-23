import itertools
import json
import logging
import os
import re
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence, override

import datasets
import exrex
import jsonlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import Dataset, load_dataset, load_from_disk
from datasets.dataset_dict import DatasetDict
from huggingface_hub import login, snapshot_download
from rouge_score.rouge_scorer import RougeScorer
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from config import Config
from util import append_dicts_to_csv, hash_doc

DATA_ROOT = Config.DATA_ROOT
OUTPUT_ROOT = Config.OUTPUT_ROOT
NUM_PROC = Config.NUM_PROCESSORS


class RagDataset(ABC):

    def __init__(
        self,
        name="retrievalqa",
        train_size: int | float = None,
        test_size: int | float = None,
        seed=42,
    ):
        """
        RagDataset is a class for loading and processing datasets for RAG (Retrieval-Augmented Generation) tasks.

        Train:Val:Test = 7:1:2 if raw dataset is not split. sample_train/test_size is only used for subsampling.
        """

        self.name = name
        self.train_size = train_size
        self.test_size = test_size
        self.seed = seed
        self.data: DatasetDict = None

        self._documents: list[dict[str, str]] = None

    @property
    def documents(self) -> list[dict[str, str]]:
        """
        Get the documents from the dataset.
        If the dataset is not loaded, it will load the dataset first.
        If the dataset is already loaded, it will return the documents.
        """
        if self.data is None:
            self.load()

        if self._documents is not None:
            return self._documents

        docs = []
        for key in self.data.keys():
            col_name = "documents"
            if "all_docs" in self.data[key].features:
                col_name = "all_docs"
            docs += list(itertools.chain.from_iterable(self.data[key][col_name]))

        seen_ids = set()
        unique_docs = []
        for doc in docs:
            tmpid = doc["id"]
            if tmpid in seen_ids:
                continue
            seen_ids.add(doc["id"])
            unique_docs.append(doc)

        if "" in seen_ids or None in seen_ids:
            warnings.warn("There exits abnormal documents without `id`")

        # for convenient indexing like docs[[1,3,5]]
        docs = np.array(unique_docs, dtype=object)

        self._documents = docs
        return self._documents

    @abstractmethod
    def load(self) -> DatasetDict: ...

    def sample(self):
        # use Dataset.train_test_split to sample the data
        if self.train_size is not None:
            if self.train_size > len(self.data["train"]):
                self.train_size = len(self.data["train"])
            else:
                self.data["train"] = self.data["train"].train_test_split(
                    train_size=self.train_size, seed=self.seed
                )["train"]
            val_size = (
                self.train_size
                if 0 <= self.train_size <= 1
                else int(self.train_size * 0.125)
            )
            self.data["validation"] = self.data["validation"].train_test_split(
                train_size=val_size, seed=self.seed
            )["train"]
        if self.test_size is not None:
            if self.test_size > len(self.data["test"]):
                self.test_size = len(self.data["test"])
            self.data["test"] = self.data["test"].train_test_split(
                train_size=self.test_size, seed=self.seed
            )["train"]

        return self.data




class DPRDataset(RagDataset):

    def __init__(
        self,
        name: str,
        datapaths: list[str | Path],
        train_size: int | float = None,
        test_size: int | float = None,
        seed=42,
    ):
        assert len(datapaths) == 2, "datapaths should contain train and dev file paths."
        self.datapaths = datapaths
        super().__init__(
            name=name,
            train_size=train_size,
            test_size=test_size,
            seed=seed,
        )

    def load(self, cache=True) -> DatasetDict:

        path = self.datapaths[0]
        cache_path = Path(str(path).replace(".json", ".arrow"))
        if cache and cache_path.exists():
            train_ds = load_from_disk(cache_path)
        else:
            with open(path, "r") as f:
                ls_of_dict = json.load(f)
            train_ds = Dataset.from_list(ls_of_dict)
            train_ds.save_to_disk(cache_path)
        train_ds = DPRDataset.preprocess(train_ds)

        # dev as test
        path = self.datapaths[1]
        cache_path = Path(str(path).replace(".json", ".arrow"))
        if cache and cache_path.exists():
            test_ds = load_from_disk(cache_path)
        else:
            with open(path, "r") as f:
                ls_of_dict = json.load(f)
            test_ds = Dataset.from_list(ls_of_dict)
            test_ds.save_to_disk(cache_path)
        test_ds = DPRDataset.preprocess(test_ds)

        ds_dict_train_val = train_ds.train_test_split(test_size=0.125, seed=self.seed)
        self.data = DatasetDict(
            {
                "train": ds_dict_train_val["train"],
                "validation": ds_dict_train_val["test"],
                "test": test_ds,
            }
        )
        self.data = self.sample()
        return self.data

    def preprocess(ds: Dataset, add_doc_id=True) -> Dataset:
        def _process_example(example: dict) -> dict:
            # question = example["question"]
            # answers = example["answers"]
            pos_docs = example["positive_ctxs"]
            all_docs = (
                example["positive_ctxs"]
                + example["negative_ctxs"]
                + example["hard_negative_ctxs"]
            )

            if add_doc_id:
                for doc in all_docs:
                    doc["id"] = hash_doc(doc["title"], doc["text"])

            return {"documents": pos_docs, "all_docs": all_docs}

        # currently keep *_ctxs columns for analysis and reproducing DPR results
        new_ds = ds.map(
            _process_example,
            remove_columns=[
                "dataset",
                # "positive_ctxs",
                # "negative_ctxs",
                # "hard_negative_ctxs",
            ],
            desc="Processing DPR examples",
            num_proc=NUM_PROC,
        )

        new_ds = new_ds.filter(
            lambda x: len(x["question"]) > 0
            and len(x["answers"]) > 0
            and len(x["documents"]) > 0,
            num_proc=NUM_PROC,
        )

        return new_ds


class DPRNQDataset(DPRDataset):

    def __init__(
        self,
        train_size: int | float = None,
        test_size: int | float = None,
        seed=42,
    ):
        super().__init__(
            name="dpr_nq",
            datapaths=[
                DATA_ROOT / "dpr/downloads/data/retriever/nq-train.json",
                DATA_ROOT / "dpr/downloads/data/retriever/nq-dev.json",
            ],
            train_size=train_size,
            test_size=test_size,
            seed=seed,
        )


class DPRTriviaQADataset(DPRDataset):

    def __init__(
        self,
        train_size: int | float = None,
        test_size: int | float = None,
        seed=42,
    ):
        super().__init__(
            name="dpr_trivia_qa",
            datapaths=[
                DATA_ROOT / "dpr/downloads/data/retriever/trivia-train.json",
                DATA_ROOT / "dpr/downloads/data/retriever/trivia-dev.json",
            ],
            train_size=train_size,
            test_size=test_size,
            seed=seed,
        )


class DPRWebQDataset(DPRDataset):

    def __init__(
        self,
        train_size: int | float = None,
        test_size: int | float = None,
        seed=42,
    ):
        super().__init__(
            name="dpr_webq",
            datapaths=[
                DATA_ROOT / "dpr/downloads/data/retriever/webq-train.json",
                DATA_ROOT / "dpr/downloads/data/retriever/webq-dev.json",
            ],
            train_size=train_size,
            test_size=test_size,
            seed=seed,
        )


class DPRCuratedTRECDataset(DPRDataset):

    def __init__(
        self,
        train_size: int | float = None,
        test_size: int | float = None,
        seed=42,
    ):
        super().__init__(
            name="dpr_curated_trec2",
            datapaths=[
                DATA_ROOT / "dpr/downloads/data/retriever/curatedtrec-train.json",
                DATA_ROOT / "dpr/downloads/data/retriever/curatedtrec-dev.json",
            ],
            train_size=train_size,
            test_size=test_size,
            seed=seed,
        )

    @override
    def load(self, cache=True) -> DatasetDict:

        path = self.datapaths[0]
        cache_path = Path(str(path).replace(".json", ".arrow"))
        if cache and cache_path.exists():
            train_ds = load_from_disk(cache_path)
        else:
            with open(path, "r") as f:
                ls_of_dict = json.load(f)
            train_ds = Dataset.from_list(ls_of_dict)
            train_ds.save_to_disk(cache_path)
        train_ds = DPRCuratedTRECDataset.preprocess(train_ds)

        # dev as test
        path = self.datapaths[1]
        cache_path = Path(str(path).replace(".json", ".arrow"))
        if cache and cache_path.exists():
            test_ds = load_from_disk(cache_path)
        else:
            with open(path, "r") as f:
                ls_of_dict = json.load(f)
            test_ds = Dataset.from_list(ls_of_dict)
            test_ds.save_to_disk(cache_path)
        test_ds = DPRCuratedTRECDataset.preprocess(test_ds)

        ds_dict_train_val = train_ds.train_test_split(test_size=0.125, seed=self.seed)
        self.data = DatasetDict(
            {
                "train": ds_dict_train_val["train"],
                "validation": ds_dict_train_val["test"],
                "test": test_ds,
            }
        )
        self.data = self.sample()
        return self.data

    @staticmethod
    def preprocess(ds: Dataset, add_doc_id=True) -> Dataset:

        # match white space regex pattern
        regex_whitespace = re.compile(r"\\s\+", re.IGNORECASE)
        regex_arbitrary = re.compile(
            r"(\.\*\?|\.\*|\.\+|\.\{[0-9,]*\}|\.)", re.IGNORECASE
        )

        # manually set the answers for some problematic cases
        d_q_a = {
            "What are the colors of the Italian flag?": [
                "green, white, and red",
                "green white red",
            ],
            "Who received the Nobel Prize in Physiology or Medicine in 1962?": [
                "Francis Crick, James Watson, and Maurice Wilkins"
            ],
            "What is the name of the airport in Dallas Ft. Worth?": [
                "Dallas/Fort Worth International Airport"
            ],
            "who are the inventors of the first transistor?": [
                "John Bardeen, Walter Brattain, and William Shockley"
            ],
            "How high is Pikes peak?": [
                "14,115 feet",
                "14115 feet",
                "14115ft",
                "14115 ft",
            ],
            "Where is South Bend?": ["Indiana", "South Bend, Indiana", "United States"],
            "how long does light travel from sun to earth?": [
                "8 minutes 12 seconds",
                "8.3 minutes",
                "8 minutes and 19 seconds",
                "8mins 20secs",
            ],
        }

        def _process_example(example: dict) -> dict:
            # question = example["question"]
            # answers = example["answers"]

            raw_ans_regex = example["answers"][0]
            if example["question"] in d_q_a:
                answers = d_q_a[example["question"]]
            else:
                # TREC answer is regex pattern, convert it to normal answer

                # convert white space regex to normal space
                ans_regex = regex_whitespace.sub(" ", raw_ans_regex)

                # convert arbitrary match regex to space
                ans_regex = regex_arbitrary.sub(" ", ans_regex)
                # since some patterns (such as +, ?,) may contain infinite options, we only keep the first option before special regex chars
                answers = list(exrex.generate(ans_regex, limit=1))

            pos_docs = example["positive_ctxs"]
            all_docs = (
                example["positive_ctxs"]
                + example["negative_ctxs"]
                + example["hard_negative_ctxs"]
            )

            if add_doc_id:
                for doc in all_docs:
                    doc["id"] = hash_doc(doc["title"], doc["text"])

            return {
                "documents": pos_docs,
                "all_docs": all_docs,
                "answers": answers,
                "raw_ans": raw_ans_regex,
            }

        # currently keep *_ctxs columns for analysis and reproducing DPR results
        new_ds = ds.map(
            _process_example,
            remove_columns=[
                "dataset",
                # "positive_ctxs",
                # "negative_ctxs",
                # "hard_negative_ctxs",
            ],
            desc="Processing DPR examples",
            num_proc=NUM_PROC,
        )

        new_ds = new_ds.filter(
            lambda x: len(x["question"]) > 0
            and len(x["answers"]) > 0
            and len(x["documents"]) > 0,
            num_proc=NUM_PROC,
        )

        return new_ds


UNIQUENAME_DATASET: dict[str, type[RagDataset]] = {
    "dpr_webq": DPRWebQDataset,
    "dpr_curated_trec2": DPRCuratedTRECDataset,
    "dpr_nq": DPRNQDataset,
    "dpr_trivia_qa": DPRTriviaQADataset,
}


def get_ragdataset(
    name: str,
    train_size: int | float = None,
    test_size: int | float = None,
    seed=42,
) -> type[RagDataset]:
    if name not in UNIQUENAME_DATASET:
        raise ValueError(f"Dataset {name} is not supported.")
    return UNIQUENAME_DATASET[name](
        train_size=train_size,
        test_size=test_size,
        seed=seed,
    )




def count_tokens(
    texts: Sequence[str] | Sequence[dict[str, str]],
    # tokenizer_path=MODEL_DIR / "NousResearch/Meta-Llama-3-8B-Instruct",
    tokenizer: PreTrainedTokenizerBase,
) -> list[int]:
    """Count the number of tokens in a list of texts."""

    # texts = [t if isinstance(t, str) else t["title"] + t["text"] for t in texts]
    # tokens = tokenizer.batch_encode_plus(texts, return_attention_mask=False)[
    #     "input_ids"
    # ]
    # return [len(token) for token in tokens]

    # not different from above, since both only use one process

    return [
        (
            len(tokenizer.encode(t))
            if isinstance(t, str)
            else len(tokenizer.encode(t["title"] + t["text"]))
        )
        for t in tqdm(texts, desc="Tokenizing")
    ]


def calc_overlap(query: str, gold_docs: Sequence[dict[str, str]]) -> dict[str, float]:
    # Calculate overlap between query and gold documents
    res = {}
    rougescorer = RougeScorer(["rouge1", "rouge2"], use_stemmer=True)
    vectorizer = TfidfVectorizer()

    tmp_rouge1 = []
    tmp_rouge2 = []
    tmp_tfidf = []
    for gold_doc in gold_docs:
        docstring = gold_doc["title"] + "\n" + gold_doc["text"]
        rouge_scores = rougescorer.score(query, docstring)
        tfidf_matrix = vectorizer.fit_transform([query, docstring])
        cosine_sim = tfidf_matrix[0].dot(tfidf_matrix[1].T).toarray()[0][0]
        tmp_rouge1.append(rouge_scores["rouge1"].fmeasure)
        tmp_rouge2.append(rouge_scores["rouge2"].fmeasure)
        tmp_tfidf.append(cosine_sim)

    res["ROUGE-1"] = sum(tmp_rouge1) / len(tmp_rouge1) if tmp_rouge1 else 0
    res["ROUGE-2"] = sum(tmp_rouge2) / len(tmp_rouge2) if tmp_rouge2 else 0
    res["TF-IDF"] = sum(tmp_tfidf) / len(tmp_tfidf) if tmp_tfidf else 0

    return res


def desc_data():

    tokenizer_path = Config.MODEL_ROOT / "NousResearch/Meta-Llama-3.1-8B-Instruct"
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        tokenizer_path, use_fast=True
    )
    output_dir = Config.OUTPUT_ROOT / "desc_data"
    output_dir.mkdir(parents=True, exist_ok=True)
    res = []
    for name, datacls in UNIQUENAME_DATASET.items():
        rag_dataset = datacls()
        ds_dict = rag_dataset.load()

        ds = datasets.concatenate_datasets([ds for ds in ds_dict.values()])
        n_questions = len(ds)

        n_ans_per_ques = (
            sum(len(ls) for ls in ds["answers"]) / n_questions if n_questions > 0 else 0
        )
        n_doc_per_ques = (
            sum(len(ls) for ls in ds["documents"]) / n_questions
            if n_questions > 0
            else 0
        )

        # def _calc_overlap_example(x:dict):
        #     return calc_overlap(x["question"], x["documents"])

        raw_cols = ds.column_names
        new_ds = ds.map(
            lambda x: calc_overlap(x["question"], x["documents"]),
            num_proc=NUM_PROC,
            desc="Calculating overlaps",
            remove_columns=raw_cols,
        )

        # faster but not loss accuracy for documents
        def _count_tokens_example(x: dict) -> dict:
            docs = x["documents"]
            if "all_docs" in x:
                docs = x["all_docs"]
            return {
                "n_q_tok": len(tokenizer.encode(x["question"])),
                "n_a_tok": [len(tokenizer.encode(ans)) for ans in x["answers"]],
                "n_d_tok": [
                    len(tokenizer.encode(doc["title"] + doc["text"])) for doc in docs
                ],
                "doc_ids": [doc["id"] for doc in docs],
            }

        token_ds = ds.map(
            _count_tokens_example,
            num_proc=NUM_PROC,
            desc="Counting tokens",
            remove_columns=raw_cols,
        )

        n_q_tok = token_ds["n_q_tok"]
        n_a_tok = list(itertools.chain.from_iterable(token_ds["n_a_tok"]))

        ids = set()
        n_d_tok = []
        for example in token_ds:
            for doc_id, len_tokens in zip(example["doc_ids"], example["n_d_tok"]):
                if doc_id in ids:
                    continue
                ids.add(doc_id)
                n_d_tok.append(len_tokens)
        # n_q_tok = count_tokens(ds["question"], tokenizer)
        # n_d_tok = count_tokens(rag_dataset.documents, tokenizer)
        # n_a_tok = count_tokens(itertools.chain.from_iterable(ds["answers"]), tokenizer)

        res.append(
            {
                "name": name,
                "n_questions": n_questions,
                "n_ans_per_ques": n_ans_per_ques,
                "n_doc_per_ques": n_doc_per_ques,
                "n_docs": len(rag_dataset.documents),
                "avg_ques_tokens": sum(n_q_tok) / len(n_q_tok) if n_q_tok else 0,
                "avg_doc_tokens": sum(n_d_tok) / len(n_d_tok) if n_d_tok else 0,
                "avg_ans_tokens": sum(n_a_tok) / len(n_a_tok) if n_a_tok else 0,
                "n_train": len(ds_dict["train"]) if "train" in ds_dict else 0,
                "n_val": len(ds_dict["validation"]) if "validation" in ds_dict else 0,
                "n_test": len(ds_dict["test"]) if "test" in ds_dict else 0,
                "ROUGE-1": sum(new_ds["ROUGE-1"]) / len(new_ds["ROUGE-1"]),
                "ROUGE-2": sum(new_ds["ROUGE-2"]) / len(new_ds["ROUGE-2"]),
                "TF-IDF": sum(new_ds["TF-IDF"]) / len(new_ds["TF-IDF"]),
            }
        )

        append_dicts_to_csv(output_dir / f"data_desc_summary.csv", res[-1:])

        output_dir4ds = output_dir / name
        output_dir4ds.mkdir(parents=True, exist_ok=True)
        pd.concat(
            [pd.Series(l).describe() for l in (n_q_tok, n_a_tok, n_d_tok)], axis=1
        ).rename(columns={0: "question", 1: "answer", 2: "document"}).T.to_csv(
            output_dir4ds / f"{name}_token_desc.csv", index=True
        )

        for name, counts in zip(["ques", "ans", "doc"], [n_q_tok, n_a_tok, n_d_tok]):
            sns.histplot(counts, bins=30, kde=True)
            plt.title(f"Token Distribution for {name} in {rag_dataset.name}")
            plt.xlabel("Number of Tokens")
            plt.ylabel("Frequency")
            plt.savefig(output_dir4ds / f"{name}_token_distr.png")
            plt.close()


if __name__ == "__main__":

    desc_data()
    # test()
    # download()
