import logging

from pathlib import Path
from typing import Any, Sequence, override
from abc import ABC

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen3ForCausalLM,
    BatchEncoding,
)


from config import Config

MODEL_DIR = Config.MODEL_ROOT


class RagGenerator(ABC):

    def __init__(self, name: str, **kwargs):
        self.name = name
        self.generator: PreTrainedModel = None
        self.generator_tokenizer: PreTrainedTokenizerBase = None

    def load(self, dir_path: Path):
        if self.generator is not None and self.generator_tokenizer is not None:
            logging.info(
                "Generator and tokenizer already loaded, skipping loading again."
            )
            return
        self.generator = AutoModelForCausalLM.from_pretrained(dir_path)
        self.generator_tokenizer = AutoTokenizer.from_pretrained(dir_path)

    def prep_inputs(
        self,
        questions: list[str],
        documents: list[dict[str, Any]],
    ):
        """Prepare inputs for generator. Each question is paired with a document"""

        content_template = (
            "Title: {doc_title}\nText: {doc_text}\n\nQuestion: {question}"
        )
        contents = []

        # TODO better handle long texts
        # like sample truncation, delete punctuation, etc.
        truncated_counts = {"doc_title": 0, "doc_text": 0, "question": 0}
        for doc, question in zip(documents, questions):
            doc_title, doc_text = doc["title"], doc["text"]
            # https://platform.openai.com/tokenizer
            # rule of thumb: one token generally corresponds to ~4 characters of text for common English text
            # This translates to roughly 3/4 of a word (so 100 tokens ~= 75 words)
            # e.g. 512 tokens ~ 2048 characters
            if len(doc_title) > 400:
                doc_title = doc_title[:400] + "..."
                # logging.info(f"Truncated doc_title: {doc_title}")
                truncated_counts["doc_title"] += 1
            if len(doc_text) > 2000:
                doc_text = doc_text[:2000] + "..."
                # logging.info(f"Truncated doc_text")
                truncated_counts["doc_text"] += 1
            if len(question) > 400:
                question = question[:400] + "..."
                truncated_counts["question"] += 1
                # logging.info(f"Truncated question: {question}")
            content = content_template.format(
                doc_title=doc_title, doc_text=doc_text, question=question
            )
            contents.append(content)
        if any(truncated_counts.values()):
            logging.debug(
                "Truncated %s doc titles, %s doc texts, %s, questions.",
                truncated_counts["doc_title"],
                truncated_counts["doc_text"],
                truncated_counts["question"],
            )

        ls_messages = [
            [
                {
                    "role": "system",
                    # "content": """You are a helpful assistant. Answer the question based on the document as few words as possible. Answer only if you are sure about the answer, otherwise say "I don't know." and don't need to explain reason.""",
                    "content": """You are a helpful assistant. Answer the question based on the document as few words as possible. If the context doesn't contain enough information, use your own knowledge. Answer only if you are sure about the answer, otherwise say "I don't know." and don't need to explain reason.""",
                },
                {"role": "user", "content": content},
            ]
            for content in contents
        ]
        inputs = self.generator_tokenizer.apply_chat_template(
            ls_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
            truncation=True,
        )
        return inputs

    def prep_inputs_combdocs(
        self,
        questions: Sequence[str],
        ls_docs: Sequence[Sequence[dict[str, str]]],
    ):
        """
        Prepare LLM inputs for multiple documents combined together.
        """

        content_template = "Context:\n{ctx}Question: {ques}"

        contents = []

        # TODO better handle long texts
        # like sample truncation, delete punctuation, etc.
        truncated_counts = {"doc_title": 0, "doc_text": 0, "question": 0}
        for documents, question in zip(ls_docs, questions):

            context = ""
            for i, doc in enumerate(documents):
                doc_title, doc_text = doc["title"], doc["text"]
                # https://platform.openai.com/tokenizer
                # rule of thumb: one token generally corresponds to ~4 characters of text for common English text
                # This translates to roughly 3/4 of a word (so 100 tokens ~= 75 words)
                # e.g. 512 tokens ~ 2048 characters
                if len(doc_title) > 400:
                    doc_title = doc_title[:400] + "..."
                    # logging.info(f"Truncated doc_title: {doc_title}")
                    truncated_counts["doc_title"] += 1
                if len(doc_text) > 2000:
                    doc_text = doc_text[:2000] + "..."
                    # logging.info(f"Truncated doc_text")
                    truncated_counts["doc_text"] += 1

                context += f"Document {i}:\nTitle: {doc_title}\nText: {doc_text}\n\n"

            if len(question) > 400:
                question = question[:400] + "..."
                truncated_counts["question"] += 1
                # logging.info(f"Truncated question: {question}")
            content = content_template.format(ctx=context, ques=question)
            contents.append(content)
        if any(truncated_counts.values()):
            logging.debug(
                "Truncated %s doc titles, %s doc texts, %s, questions.",
                truncated_counts["doc_title"],
                truncated_counts["doc_text"],
                truncated_counts["question"],
            )

        ls_messages = [
            [
                {
                    "role": "system",
                    "content": """You are a helpful assistant. Answer the question based on the document as few words as possible. Answer only if you are sure about the answer, otherwise say "I don't know." and don't need to explain reason.""",
                },
                {"role": "user", "content": content},
            ]
            for content in contents
        ]
        inputs = self.generator_tokenizer.apply_chat_template(
            ls_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
            truncation=True,
        )
        return inputs

    def prep_inputs_onlyques(
        self,
        questions: list[str],
        documents: list[dict[str, Any]] = None,
    ):
        content_template = "Question: {question}"

        contents = []

        # TODO better handle long texts
        # like sample truncation, delete punctuation, etc.
        for question in questions:
            content = content_template.format(question=question)
            contents.append(content)

        ls_messages = [
            [
                {
                    "role": "system",
                    "content": """You are a helpful assistant. Answer the question as few words as possible. Answer only if you are sure about the answer, otherwise say "I don't know." and don't need to explain reason.""",
                },
                {"role": "user", "content": content},
            ]
            for content in contents
        ]
        inputs = self.generator_tokenizer.apply_chat_template(
            ls_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
            truncation=True,
        )
        return inputs

    def generate(
        self,
        inputs: BatchEncoding,
        batch_size: int = 1,
        max_new_tokens=256,
    ):
        answers = []
        for i in range(0, len(inputs["input_ids"]), batch_size):
            input_ids = inputs["input_ids"][i : i + batch_size]
            attention_mask = inputs["attention_mask"][i : i + batch_size]

            outputs = self.generator.generate(
                input_ids.to(self.generator.device),
                attention_mask=attention_mask.to(self.generator.device),
                max_new_tokens=max_new_tokens,
                eos_token_id=self.generator_tokenizer.eos_token_id,
                # do_sample=False,
                # temperature=None,
                # top_p=None,
                pad_token_id=self.generator_tokenizer.pad_token_id,
            )

            # shape: (batch_size, ans_seq_len)
            ans_ids = outputs[:, input_ids.shape[1] :]

            answers.extend(
                self.generator_tokenizer.batch_decode(ans_ids, skip_special_tokens=True)
            )

        return answers

    def calc_ansproba_givenctx(
        self,
        inputs: BatchEncoding,
        answer: str,
    ):
        """Calculate p(answer|context). Only for auto-regressive models."""

        n_ctxs = inputs["input_ids"].shape[0]

        # TODO check if necessary to add eos_token to the end of each answer
        # print(inputs["input_ids"].shape, inputs["attention_mask"].shape)  # shape: (batch_size, seq_len)
        # need to add eos_token to the answer to make sure it is mutually exclusive
        # torch.cuda.synchronize() # for accurate timing. result is that .to is not slow
        ans_tokenized = self.generator_tokenizer(
            answer + self.generator_tokenizer.eos_token,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.generator.device)
        # torch.cuda.synchronize()

        # logging.debug("debugging answer tokenization:")
        # logging.debug(ans_tokenized["input_ids"])
        # if logging.getLogger().isEnabledFor(logging.DEBUG):
        #     logging.debug(
        #         self.generator_tokenizer.batch_decode(
        #             ans_tokenized["input_ids"], skip_special_tokens=False
        #         )
        #     )  # decode the answer tokens

        forward_input_ids = torch.cat(
            [
                inputs["input_ids"],
                ans_tokenized["input_ids"].expand(n_ctxs, -1),
            ],
            dim=1,
        )
        forward_attention_mask = torch.cat(
            [
                inputs["attention_mask"],
                ans_tokenized["attention_mask"].expand(n_ctxs, -1),
            ],
            dim=1,
        )

        # logging.debug(forward_input_ids.shape, forward_attention_mask.shape)  # shape: (batch_size, seq_len)
        # TODO could dynamically adjust the batch size based on the GPU memory
        outputs = self.generator.forward(
            forward_input_ids,
            attention_mask=forward_attention_mask,
        )

        # get the logits and proba for each token in the predicted answer
        if forward_input_ids.shape[1] != outputs["logits"].shape[1]:
            raise RuntimeError(
                f"input_ids length {forward_input_ids['input_ids'].shape[1]} does not match logits length {outputs.logits.shape[1]}."
            )

        # shape: (batch_size, seq_len, vocab_size)
        predans_logits = outputs["logits"][:, inputs["input_ids"].shape[1] - 1 : -1, :]
        predans_proba = torch.softmax(predans_logits, dim=-1)

        # get the proba for the provided answer
        # shape: (batch_size, ans_seq_len)
        ans_proba = predans_proba.gather(
            dim=-1,
            index=ans_tokenized["input_ids"].expand(n_ctxs, -1).unsqueeze(-1),
        ).squeeze(-1)

        # return the product of the probabilities for the provided answer
        return ans_proba.prod(dim=-1).squeeze()  # shape: (batch_size,)


class Llama3_8B_Instruct(RagGenerator):

    def __init__(self, name="meta-llama-3-8b-instruct", **kwargs):
        super().__init__(name, **kwargs)

    @override
    def load(self, dir_path=MODEL_DIR / "NousResearch/Meta-Llama-3-8B-Instruct"):
        # meta-llama / Meta-Llama-3-8B-Instruct is not available on HuggingFace
        if self.generator is not None and self.generator_tokenizer is not None:
            logging.info(
                "Generator and tokenizer already loaded, skipping loading again."
            )
            return
        self.generator = LlamaForCausalLM.from_pretrained(
            dir_path,
            device_map="auto",
        )

        self.generator_tokenizer = AutoTokenizer.from_pretrained(
            dir_path,
            padding_side="left",
            use_fast=True,
        )
        if self.generator_tokenizer.pad_token is None:
            self.generator_tokenizer.pad_token = self.generator_tokenizer.eos_token


class Llama31_8B_Instruct(RagGenerator):

    def __init__(self, name="meta-llama-3.1-8b-instruct", **kwargs):
        super().__init__(name, **kwargs)

    @override
    def load(self, dir_path=MODEL_DIR / "NousResearch/Meta-Llama-3.1-8B-Instruct"):
        # meta-llama / Meta-Llama-3.1-8B-Instruct is not available on HuggingFace
        if self.generator is not None and self.generator_tokenizer is not None:
            logging.info(
                f"Generator and tokenizer already loaded, skipping loading again."
            )
            return
        self.generator = LlamaForCausalLM.from_pretrained(
            dir_path,
            device_map="auto",
        )

        self.generator_tokenizer = AutoTokenizer.from_pretrained(
            dir_path,
            padding_side="left",
            use_fast=True,
        )
        if self.generator_tokenizer.pad_token is None:
            self.generator_tokenizer.pad_token = self.generator_tokenizer.eos_token

class Qwen3_4B_Instruct(RagGenerator):

    def __init__(self, name="qwen3-4b-instruct-2507", **kwargs):
        super().__init__(name, **kwargs)

    @override
    def load(self, dir_path=MODEL_DIR / "Qwen/Qwen3-4B-Instruct-2507"):
        if self.generator is not None and self.generator_tokenizer is not None:
            logging.info(
                "Generator and tokenizer already loaded, skipping loading again."
            )
            return
        self.generator = Qwen3ForCausalLM.from_pretrained(
            dir_path,
            device_map="auto",
        )
        self.generator_tokenizer = AutoTokenizer.from_pretrained(
            dir_path,
            padding_side="left",
            use_fast=True,
        )


class Mistral7BInsV03(RagGenerator):

    def __init__(self, name="mistral-7b-instruct-v0.3", **kwargs):
        super().__init__(name, **kwargs)

    @override
    def load(self, dir_path=MODEL_DIR / "mistralai/Mistral-7B-Instruct-v0.3"):
        if self.generator is not None and self.generator_tokenizer is not None:
            logging.info(
                "Generator and tokenizer already loaded, skipping loading again."
            )
            return
        self.generator = AutoModelForCausalLM.from_pretrained(
            dir_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.generator_tokenizer = AutoTokenizer.from_pretrained(
            dir_path, padding_side="left", use_fast=True
        )
        if self.generator_tokenizer.pad_token is None:
            self.generator_tokenizer.pad_token = self.generator_tokenizer.eos_token

GENERATOR_CLASSES = {
    "meta-llama-3-8b-instruct": Llama3_8B_Instruct,
    "meta-llama-3.1-8b-instruct": Llama31_8B_Instruct,
    "qwen3-4b-instruct-2507": Qwen3_4B_Instruct,
    "mistral-7b-instruct-v0.3": Mistral7BInsV03,
}


def get_generator(name: str, **kwargs) -> RagGenerator:
    if name in GENERATOR_CLASSES:
        gen = GENERATOR_CLASSES[name](name, **kwargs)
    else:
        raise ValueError(f"Unsupported generator name: {name}")

    return gen
