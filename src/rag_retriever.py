import itertools
import logging
import os
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence, override

import numpy as np
import torch
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    DPRContextEncoder,
    DPRContextEncoderTokenizerFast,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizerFast,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2TokenizerFast,
    Qwen3ForCausalLM,
)

# set the jax of bm25s to cpu to avoid OOM
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import bm25s
import Stemmer

from ann_indexs import ANNIndex
from config import Config
from util import SimilarityMetric, patch_call

SHOW_PROGRESS = Config.SHOW_PROGRESS
MODEL_DIR = Config.MODEL_ROOT
NUM_PROCESSORS = Config.NUM_PROCESSORS


class RagRetriever(ABC):
    def __init__(
        self,
        name: str = "dpr",
        metric: str = "dot",
        pretrained=True,
        ann_name="bruteforce",
        **kwargs,
    ):
        self.name = name
        self.documents: np.ndarray = None
        self.doc_ids: np.ndarray = None
        self.ann_name = ann_name
        self.index: ANNIndex | bm25s.BM25 = None
        self.metric = metric
        self.calc_sim_matrix_func = SimilarityMetric.get_sim_matrix_func(metric)
        self.calc_sim_batch_func = SimilarityMetric.get_sim_batch_func(metric)

        self.ques_model: PreTrainedModel = None
        self.ques_tokenizer: PreTrainedTokenizerBase = None
        self.doc_model: PreTrainedModel = None
        self.doc_tokenizer: PreTrainedTokenizerBase = None

        self.pretrained = pretrained

    def save_state_dict(self, dir_path: Path | str):
        # the tokenizer and other config is not saved. Typically used in training
        os.makedirs(dir_path, exist_ok=True)
        if self.ques_model is None:
            warnings.warn(
                "Failed to save ques_model: ques_model is not initialized yet"
            )
        else:
            torch.save(
                self.ques_model.state_dict(), os.path.join(dir_path, "ques_model.pt")
            )
        if self.doc_model is None:
            warnings.warn("Failed to save doc_model: doc_model is not initialized yet")
        else:
            torch.save(
                self.doc_model.state_dict(), os.path.join(dir_path, "doc_model.pt")
            )

    def load_state_dict(self, dir_path: Path | str):

        if self.ques_model is None:
            warnings.warn(
                "Failed to load ques_model: ques_model is not initialized yet"
            )
        else:
            self.ques_model.load_state_dict(
                torch.load(os.path.join(dir_path, "ques_model.pt"))
            )
        if self.doc_model is None:
            warnings.warn("Failed to load doc_model: doc_model is not initialized yet")
        else:
            self.doc_model.load_state_dict(
                torch.load(os.path.join(dir_path, "doc_model.pt"))
            )

    def load(self, dir_path: Path | str):

        if (
            self.ques_model is not None
            and self.doc_model is not None
            and self.ques_tokenizer is not None
            and self.doc_tokenizer is not None
        ):
            logging.info(
                "Retriever models and tokenizers already loaded, skipping loading again."
            )
            return

        if self.pretrained:
            self.ques_model = AutoModel.from_pretrained(dir_path, device_map="auto")
            self.doc_model = self.ques_model
        else:
            self.ques_model = AutoModel.from_config(
                AutoConfig.from_pretrained(dir_path)
            ).to("cuda")
            self.doc_model = self.ques_model

        self.ques_tokenizer = AutoTokenizer.from_pretrained(dir_path)
        self.doc_tokenizer = self.ques_tokenizer

    def train(self):
        self.ques_model.train()
        self.doc_model.train()

    def eval(self):
        self.ques_model.eval()
        self.doc_model.eval()

    def build_index(
        self,
        documents: Sequence[Sequence[dict[str, Any]]],
    ):
        if not isinstance(documents, (np.ndarray, torch.Tensor)):
            # for convenient indexing like documents[[1,3,5]]
            documents = np.array(documents)
        self.documents = documents
        self.doc_ids = np.array([d["id"] for d in documents])

        def _embed_docs_batch(
            docs: Sequence[dict[str, Any]], batch_size: int = 32
        ) -> torch.FloatTensor:
            all_embs = []
            n_batches = np.ceil(len(docs) / batch_size).astype(int)
            for i in tqdm(range(n_batches), desc="Embedding documents", unit="batch"):
                batch_docs = docs[i * batch_size : (i + 1) * batch_size]
                batch_embs = self.emb_doc(batch_docs).to("cpu")
                all_embs.append(batch_embs)
            return torch.cat(all_embs, dim=0)

        doc_embs = _embed_docs_batch(documents)

        # TODO
        # Build an approximate nearest neighbor index
        # Currently, we are just using brute force for simplicity
        self.index = ANNIndex(name=self.ann_name, metric=self.metric)
        self.index.build(doc_embs)

        return self.index

    @torch.no_grad()
    def retrieve(
        self,
        questions: Sequence[str],
        n_neighbors: int = 5,
        **kwargs,
    ) -> tuple[Sequence[Sequence[dict[str, Any]]], torch.FloatTensor]:
        ls_nn_idxs = []
        ls_nn_scores = []
        batch_size = 32
        for i in range(0, len(questions), batch_size):
            ques_embs = self.emb_ques(questions[i : i + batch_size])
            nn_idxs, nn_scores = self.index.search(ques_embs, n_neighbors=n_neighbors)
            ls_nn_idxs.append(nn_idxs)
            ls_nn_scores.append(nn_scores)

        nn_idxs = torch.vstack(ls_nn_idxs)
        nn_scores = torch.vstack(ls_nn_scores)

        return self.documents[nn_idxs], nn_scores

    def calc_sim(
        self,
        questions: list[str],
        ls_docs: Sequence[Sequence[dict[str, str]]],
    ):
        ques_embs = self.emb_ques(questions)
        n_docs = len(ls_docs[0])
        assert all(len(docs) == n_docs for docs in ls_docs)
        docs = list(itertools.chain.from_iterable(ls_docs))
        ls_doc_embs = self.emb_doc(docs).view(ques_embs.shape[0], n_docs, -1)

        return self.calc_sim_batch_func(ques_embs, ls_doc_embs)

    def emb_doc_forward(
        self, documents: Sequence[dict[str, Any]], max_length: int = 512
    ) -> torch.FloatTensor:
        """
        Embed a batch of documents.
        Each document is a dictionary with "title" and "text" keys.
        The embedding is the pooled output of the document model. DPR's dimension is 768.
        max_length is for the tokenizer to truncate the input text.
        """
        text_batch = [doc["title"] for doc in documents]
        text_pair_batch = [doc["text"] for doc in documents]
        inputs = self.ques_tokenizer(
            text=text_batch,
            text_pair=text_pair_batch,
            padding=True,
            return_tensors="pt",
            truncation="only_second",
            max_length=max_length,
        )
        if self.doc_model.device.type == "cuda":
            inputs = inputs.to(self.doc_model.device)
        with torch.autocast(device_type=self.doc_model.device.type):
            outputs = self.doc_model.forward(**inputs)

        return inputs, outputs

    @abstractmethod
    def emb_doc(
        self, documents: Sequence[dict[str, Any]], max_length: int = 512
    ) -> torch.FloatTensor: ...

    def emb_ques_forward(
        self, questions: Sequence[str], max_length: int = 512
    ) -> torch.FloatTensor:
        """
        Embed a batch of questions.
        Each question is a string.
        The embedding is the pooled output of the question model. DPR's dimension is 768.
        max_length is for the tokenizer to truncate the input text.
        """
        inputs = self.ques_tokenizer(
            text=questions,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=max_length,
        )
        if self.ques_model.device.type == "cuda":
            inputs = inputs.to(self.ques_model.device)
        with torch.autocast(device_type=self.ques_model.device.type):
            outputs = self.ques_model.forward(**inputs)

        return inputs, outputs

    @abstractmethod
    def emb_ques(
        self, questions: Sequence[str], max_length: int = 512
    ) -> torch.FloatTensor: ...

    def calc_docproba_given_ques(
        self,
        questions: list[str],
        ls_docs: list[list[dict[str, str]]],
        sim_scores: torch.FloatTensor = None,
    ):
        """
        Calculate document probabilities given question.
        questions: (batch_size, )
        ls_docs: (batch_size, n_docs)
        sim_scores: (batch_size, n_docs), it will not be used if modelname4docproba_given_ques!="retr_emb_ref"
        """

        if sim_scores is None:
            # shape: (batch_size, n_docs)
            sim_scores = self.calc_sim(questions, ls_docs)
        else:
            if len(questions) == 1 and sim_scores.dim() == 1:
                sim_scores = sim_scores.reshape(1, len(ls_docs[0]))

        # TODO the theoretical explanation of this part is not clear
        # since the denominator is only part of the documents instead of all documents
        # the probabilty might be inaccurate, but the order among answers should be preserved
        # since the answer probabilty all multiply by the same denominator
        return torch.softmax(sim_scores, dim=1)  # shape: (batch_size, n_docs)

    def calc_docproba_given_quesdocs(
        self,
        questions: list[str],
        ls_docs: list[list[dict[str, str]]],
        docsets: list[list[dict[str, str]]],
        sim_scores: torch.FloatTensor = None,
    ):
        """
        Calculate document probabilities given question and documents.
        questions: (batch_size, )
        ls_docs: (batch_size, n_docs)
        sim_scores: (batch_size, n_docs)
        """

        if sim_scores is None:
            # shape: (batch_size, n_docs)
            querys = []
            for ques, docset in zip(questions, docsets):
                # querys.append(
                #     ques
                #     + "\n\n"
                #     + "\n\n".join([d["title"] + "\n" + d["text"] for d in docset])
                # )
                querys.append(
                    f"Instruct: Given the question and documents, retrieve the relevant documents to answer the question. Question: {ques} Documents: "
                    + "\n\n"
                    + "\n\n".join(
                        [
                            f"Document {i+1}: {d['title']}\n{d['text']}"
                            for i, d in enumerate(docset)
                        ]
                    )
                )
            sim_scores = self.calc_sim(querys, ls_docs)
        else:
            if len(questions) == 1 and sim_scores.dim() == 1:
                sim_scores = sim_scores.reshape(1, len(ls_docs[0]))

        # TODO the theoretical explanation of this part is not clear
        # since the denominator is only part of the documents instead of all documents
        # the probabilty might be inaccurate, but the order among answers should be preserved
        # since the answer probabilty all multiply by the same denominator
        return torch.softmax(sim_scores, dim=1)  # shape: (batch_size, n_docs)


class BM25(RagRetriever):

    def __init__(self, name: str = "bm25", metric: str = "dot", **kwargs):
        super().__init__(name, metric, False)

    @override
    def load(self, dir_path: Path | str = None):
        # bm25 does not have model to load
        pass

    @override
    def save_state_dict(self, dir_path):
        # BM25 does not have state dict to save
        pass

    @override
    def load_state_dict(self, dir_path):
        # BM25 does not have state dict to load
        pass

    @override
    def emb_doc_forward(self, documents, max_length=512):
        # TODO implement the inverse document frequency (IDF) weighting for BM25
        raise NotImplementedError("BM25 emb_doc_forward is not implemented yet")

    @override
    def emb_ques_forward(self, questions, max_length=512):
        # TODO implement the inverse document frequency (IDF) weighting for BM25
        raise NotImplementedError("BM25 emb_ques_forward is not implemented yet")

    @override
    def emb_doc(self, documents, max_length=512):
        # BM25 does not have document embedding, it will be represented by the tokenized form in the index
        raise NotImplementedError("BM25 emb_doc is not implemented yet")

    @override
    def emb_ques(self, questions, max_length=512):
        # BM25 does not have question embedding, it will be represented by the tokenized form in the index
        raise NotImplementedError("BM25 emb_ques is not implemented yet")

    @override
    def train(self):
        # BM25 does not need training
        pass

    @override
    def eval(self):
        # BM25 does not need eval
        pass

    @override
    def build_index(
        self,
        documents: Sequence[Sequence[dict[str, Any]]],
        stemmer=Stemmer.Stemmer("english"),
    ):
        """
        Build a BM25 index for the given corpus.
        If stemmer is provided, it will be used to stem the tokens.
        """

        logging.info("Building BM25 index...")
        if not isinstance(documents, (np.ndarray, torch.Tensor)):
            # for convenient indexing like documents[[1,3,5]]
            documents = np.array(documents)
        self.documents = documents

        def convert_dictdocs_to_strs(documents: list[dict[str, str]]) -> list[str]:
            """
            Convert a list of documents from dict format to string format.
            Each document is a dictionary with "title" and "text" keys.
            """

            return [f"Title: {doc['title']}\nText: {doc['text']}" for doc in documents]

        if not isinstance(documents[0], str):
            documents = convert_dictdocs_to_strs(documents)

        # Tokenize the corpus and only keep the ids (faster and saves memory)
        corpus_tokens = bm25s.tokenize(
            documents, stopwords="en", stemmer=stemmer, show_progress=SHOW_PROGRESS
        )

        # Create the BM25 model and index the corpus
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=SHOW_PROGRESS)
        self.index = retriever
        return retriever

    @override
    def retrieve(
        self,
        questions,
        n_neighbors=5,
        stemmer=Stemmer.Stemmer("english"),
        num_proc=NUM_PROCESSORS,
        stopwords="english",
    ):
        query_tokens = bm25s.tokenize(
            questions,
            stopwords=stopwords,
            stemmer=stemmer,
            show_progress=SHOW_PROGRESS,
        )

        # Retrieve the top_k documents
        # seens like `n_threads` only use for thread level instead of process level
        # and it could be optimized by parallelizing the retrieval
        nn_idxs, scores = self.index.retrieve(
            query_tokens,
            k=n_neighbors,
            return_as="tuple",
            show_progress=SHOW_PROGRESS,
            n_threads=num_proc,
        )
        return self.documents[nn_idxs], scores

    @override
    def calc_sim(
        self,
        questions: list[str],
        ls_docs: Sequence[Sequence[dict[str, str]]],
        stemmer=Stemmer.Stemmer("english"),  # only used for BM25
        num_proc=Config,  # only for BM25 now
        stopwords="english",  # only for BM25 now
    ):
        """
        questions: (batch_size, )
        ls_docs: (batch_size, n_docs)
        """
        # there is not emb in BM25
        # it will be very slow since each question will need to compare with all documents instead of the given ls_docs
        # https://github.com/xhluca/bm25s/issues/61
        # https://github.com/xhluca/bm25s/blob/078b64e5e4f8990a880b24dbc1ea58f8fadfe84a/bm25s/__init__.py#L636-L640
        query_tokens = bm25s.tokenize(
            questions,
            stopwords=stopwords,
            stemmer=stemmer,
            show_progress=SHOW_PROGRESS,
        )
        doc_ids, scores = self.index.retrieve(
            query_tokens,
            corpus=self.doc_ids,
            k=len(self.documents),
            return_as="tuple",
            show_progress=SHOW_PROGRESS,
            n_threads=num_proc,
        )

        tmp_ls_scores = []
        # TODO could speed up
        for ids, scs, docs in zip(doc_ids, scores, ls_docs):
            d_id_score = dict(zip(ids, scs))
            tmp_ls_scores.append([d_id_score[d["id"]] for d in docs])

        return torch.tensor(tmp_ls_scores)


class DPR(RagRetriever):

    def __init__(
        self,
        name: str = "dpr",
        metric: str = "dot",
        pretrained=True,
        ann_name="bruteforce",
        **kwargs,
    ):
        super().__init__(name, metric, pretrained, ann_name=ann_name, **kwargs)

    @override
    def load(self, dir_path: Path | str = None):
        if (
            self.ques_model is not None
            and self.doc_model is not None
            and self.ques_tokenizer is not None
            and self.doc_tokenizer is not None
        ):
            logging.info(
                "Retriever models and tokenizers already loaded, skipping loading again."
            )
            return

        ques_dir = MODEL_DIR / "facebook/dpr-question_encoder-single-nq-base"
        doc_dir = MODEL_DIR / "facebook/dpr-ctx_encoder-single-nq-base"
        if self.pretrained:
            self.ques_model = DPRQuestionEncoder.from_pretrained(
                ques_dir, device_map="auto"
            )
            self.doc_model = DPRContextEncoder.from_pretrained(
                doc_dir, device_map="auto"
            )
        else:
            self.ques_model = AutoModel.from_config(
                AutoConfig.from_pretrained(ques_dir)
            ).to("cuda")
            self.doc_model = AutoModel.from_config(
                AutoConfig.from_pretrained(doc_dir)
            ).to("cuda")

        # https://github.com/facebookresearch/DPR/blob/a31212dc0a54dfa85d8bfa01e1669f149ac832b7/dpr/models/pytext_models.py#L30
        # https://github.com/huggingface/transformers/issues/12926
        # It seens like the question tokenizer and document tokenizer are acually the same, and the implementation in transformers might be redundant.
        self.ques_tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(ques_dir)
        self.doc_tokenizer = DPRContextEncoderTokenizerFast.from_pretrained(doc_dir)

    def emb_doc(
        self, documents: Sequence[dict[str, Any]], max_length: int = 512
    ) -> torch.FloatTensor:
        """
        Embed a batch of documents.
        Each document is a dictionary with "title" and "text" keys.
        The embedding is the pooled output of the document model. DPR's dimension is 768.
        max_length is for the tokenizer to truncate the input text.
        """

        # TODO Sequence Classification pooled output vs last hidden state
        # default embedding is Sequence Classification pooled output
        # https://huggingface.co/docs/transformers/en/model_doc/dpr#transformers.models.dpr.modeling_dpr.DPRContextEncoderOutput
        # but it seems that pooled output might have some issues
        # https://github.com/huggingface/transformers/issues/4048
        inputs, outputs = self.emb_doc_forward(documents, max_length)
        return outputs.pooler_output

    def emb_ques(
        self, questions: Sequence[str], max_length: int = 512
    ) -> torch.FloatTensor:
        """
        Embed a batch of questions.
        Each question is a string.
        The embedding is the pooled output of the question model. DPR's dimension is 768.
        max_length is for the tokenizer to truncate the input text.
        """
        # https://huggingface.co/docs/transformers/v4.37.1/en/model_doc/dpr#transformers.DPRQuestionEncoder
        inputs, outputs = self.emb_ques_forward(questions, max_length)
        return outputs.pooler_output


class Contriever(RagRetriever):

    def __init__(
        self,
        name: str = "contriever",
        metric: str = "dot",
        pretrained=True,
        ann_name="bruteforce",
        **kwargs,
    ):
        super().__init__(name, metric, pretrained, ann_name=ann_name, **kwargs)

    @override
    def load(self, dir_path: Path | str = MODEL_DIR / "facebook/contriever"):

        super().load(dir_path)

    @override
    def load_state_dict(self, dir_path):
        # only need to load one since the question model and document model are the same
        os.makedirs(dir_path, exist_ok=True)
        if self.ques_model is None:
            warnings.warn(
                "Failed to load ques_model: ques_model is not initialized yet"
            )
        else:
            self.ques_model.load_state_dict(
                torch.load(os.path.join(dir_path, "ques_model.pt"))
            )
            self.doc_model = self.ques_model

    @override
    def save_state_dict(self, dir_path):
        # only need to save one since the question model and document model are the same
        os.makedirs(dir_path, exist_ok=True)
        if self.ques_model is None:
            warnings.warn(
                "Failed to save ques_model: ques_model is not initialized yet"
            )
        else:
            torch.save(
                self.ques_model.state_dict(), os.path.join(dir_path, "ques_model.pt")
            )

    def emb_doc(self, documents, max_length=512):
        inputs, outputs = super().emb_doc_forward(documents, max_length)
        # mean pooling
        # https://huggingface.co/facebook/contriever
        token_embeddings = outputs[0]
        mask = inputs["attention_mask"]
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings

    def emb_ques(self, questions, max_length=512):
        inputs, outputs = super().emb_ques_forward(questions, max_length)
        # mean pooling
        token_embeddings = outputs[0]
        mask = inputs["attention_mask"]
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings


class Qwen3Emb8B(RagRetriever):

    task = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(
        self,
        name: str = "qwen3-embedding-8b",
        metric: str = "dot",
        pretrained=True,
        ann_name: str = "bruteforce",
        **kwargs,
    ):
        super().__init__(name, metric, pretrained, ann_name=ann_name, **kwargs)

    @override
    def load(self, dir_path: Path | str = MODEL_DIR / "Qwen/Qwen3-Embedding-8B"):

        if (
            self.ques_model is not None
            and self.doc_model is not None
            and self.ques_tokenizer is not None
            and self.doc_tokenizer is not None
        ):
            logging.info(
                "Retriever models and tokenizers already loaded, skipping loading again."
            )
            return

        if self.pretrained:
            self.ques_model = AutoModel.from_pretrained(dir_path, device_map="auto")
            self.doc_model = self.ques_model
        else:
            self.ques_model = AutoModel.from_config(
                AutoConfig.from_pretrained(dir_path)
            ).to("cuda")
            self.doc_model = self.ques_model

        self.ques_tokenizer = AutoTokenizer.from_pretrained(
            dir_path, padding_side="left"
        )
        self.doc_tokenizer = self.ques_tokenizer

    @override
    def load_state_dict(self, dir_path):
        # only need to load one since the question model and document model are the same
        if self.ques_model is None:
            warnings.warn(
                "Failed to load ques_model: ques_model is not initialized yet"
            )
        else:
            self.ques_model.load_state_dict(
                torch.load(os.path.join(dir_path, "ques_model.pt"))
            )
            self.doc_model = self.ques_model

    @override
    def save_state_dict(self, dir_path):
        # only need to save one since the question model and document model are the same
        os.makedirs(dir_path, exist_ok=True)
        if self.ques_model is None:
            warnings.warn(
                "Failed to save ques_model: ques_model is not initialized yet"
            )
        else:
            torch.save(
                self.ques_model.state_dict(), os.path.join(dir_path, "ques_model.pt")
            )

    def emb_doc(self, documents, max_length=512):
        inputs, outputs = super().emb_doc_forward(documents, max_length)
        # https://huggingface.co/Qwen/Qwen3-Embedding-8B
        last_hidden_states = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths,
            ]

    def emb_ques(self, questions, max_length=512):
        inputs, outputs = super().emb_ques_forward(questions, max_length)
        # https://huggingface.co/Qwen/Qwen3-Embedding-8B
        last_hidden_states = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths,
            ]

    @override
    def emb_ques_forward(
        self, questions: Sequence[str], max_length: int = 512
    ) -> torch.FloatTensor:
        """
        Embed a batch of questions.
        Each question is a string.
        max_length is for the tokenizer to truncate the input text.
        """
        queries = [Qwen3Emb8B.get_detailed_instruct(Qwen3Emb8B.task, q) for q in questions]
        inputs = self.ques_tokenizer(
            text=queries,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=max_length,
        )
        if self.ques_model.device.type == "cuda":
            inputs = inputs.to(self.ques_model.device)
        with torch.autocast(device_type=self.ques_model.device.type):
            outputs = self.ques_model.forward(**inputs)

        return inputs, outputs

    @staticmethod
    def get_detailed_instruct(task_description: str, query: str) -> str:
        return f"Instruct: {task_description}\nQuery:{query}"


RETRIEVER_CLASSES = {
    "bm25": BM25,
    "dpr": DPR,
    "contriever": Contriever,
    "qwen3-embedding-8b": Qwen3Emb8B,
}


def get_retriever(
    name: str,
    pretrained=True,
    metric: str = "dot",
    ann_name: str = "bruteforce",
    **kwargs,
) -> RagRetriever:
    if name in RETRIEVER_CLASSES:
        retriever = RETRIEVER_CLASSES[name](
            name, pretrained=pretrained, metric=metric, ann_name=ann_name, **kwargs
        )
    else:
        raise ValueError(f"Unsupported retriever name: {name}")
    return retriever
