from abc import ABC
from typing import Any, Sequence, override

import torch

from rag_generator import get_generator
from rag_retriever import get_retriever


class RagModel(ABC):

    def __init__(
        self,
        name: str = "no-retrieval",
        gen_name="qwen3-4b-instruct-250701",
        retr_name="dpr",
        relv_name=None,
        gen_kwargs: dict[str, Any] = None,
        retr_kwargs: dict[str, Any] = None,
        relv_kwargs: dict[str, Any] = None,
    ):
        self.name = name
        self.gen_name = gen_name
        self.retr_name = retr_name
        self.relv_name = relv_name
        self.retriever = get_retriever(name=retr_name, **(retr_kwargs or {}))

        if relv_name is None:
            self.relv_model = None
        elif relv_name == "ref_retr_name":
            # same as the the retriever if retriever is not be trained
            self.relv_model = self.retriever
        else:
            self.relv_model = get_retriever(name=relv_name, **(relv_kwargs or {}))

        self.generator = get_generator(name=gen_name, **(gen_kwargs or {}))

    def load(self):
        self.retriever.load()
        if self.relv_model is not None and self.relv_model is not self.retriever:
            self.relv_model.load()
        self.generator.load()

    def generate(
        self,
        questions: str,
        n_neighbors=5,
        ls_docs: Sequence[Sequence[dict[str, str]]] = None,
        sim_scores: torch.FloatTensor = None,
        batch_size=1,
        max_new_tokens=256,
    ) -> list[str]:
        """
        Full RAG generation pipeline:
        1. If documents is None, retrieve documents using the retriever.
        2. Generate candidate answers from the documents.
        3. Choose the best candidate answer.
        """
        # if ls_docs is None:
        #     ls_docs, sim_scores = self.retriever.retrieve(
        #         questions=questions,
        #         n_neighbors=n_neighbors,
        #     )

        inputs = self.generator.prep_inputs_onlyques(questions)

        answers = self.generator.generate(
            inputs,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )

        return answers


class VanillaRagModel(RagModel):

    def __init__(
        self,
        name: str = "vanilla",
        gen_name="qwen3-4b-instruct-250701",
        retr_name="dpr",
        relv_name="dpr",
        gen_kwargs: dict[str, Any] = None,
        retr_kwargs: dict[str, Any] = None,
        relv_kwargs: dict[str, Any] = None,
    ):
        super().__init__(
            name=name,
            gen_name=gen_name,
            retr_name=retr_name,
            relv_name=relv_name,
            gen_kwargs=gen_kwargs,
            retr_kwargs=retr_kwargs,
            relv_kwargs=relv_kwargs,
        )

    @override
    def generate(
        self,
        questions,
        n_neighbors=5,
        ls_docs=None,
        sim_scores=None,
        batch_size=1,
        max_new_tokens=256,
    ):
        if ls_docs is None:
            ls_docs, sim_scores = self.retriever.retrieve(
                questions=questions,
                n_neighbors=n_neighbors,
            )

        inputs = self.generator.prep_inputs_combdocs(questions, ls_docs)

        answers = self.generator.generate(
            inputs,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )

        return answers


RAGMODEL_CLASSES = {
    "noretr": RagModel,
    "vanilla": VanillaRagModel,
}


def get_ragmodel(
    name: str,
    gen_name="qwen3-4b-instruct-250701",
    retr_name="dpr",
    relv_name=None,
    gen_kwargs: dict[str, Any] = None,
    retr_kwargs: dict[str, Any] = None,
    relv_kwargs: dict[str, Any] = None,
) -> RagModel:
    if name in RAGMODEL_CLASSES:
        return RAGMODEL_CLASSES[name](
            name,
            gen_name=gen_name,
            retr_name=retr_name,
            relv_name=relv_name,
            gen_kwargs=gen_kwargs,
            retr_kwargs=retr_kwargs,
            relv_kwargs=relv_kwargs,
        )
    else:
        raise ValueError(f"Unsupported RAG model name: {name}")
