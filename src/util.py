import csv
import functools
import hashlib
import logging
import re
import string
import threading
import time
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeVar

import torch
from torch import nn


# for type hint of nn.Module.__call__
# https://github.com/pytorch/pytorch/issues/74746
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _returns_nn_module_call(*args):
    return nn.Module.__call__


def patch_call(src_func: Callable[_P, _R]) -> Callable[..., Callable[_P, _R]]:
    return _returns_nn_module_call


class SimilarityMetric:
    """A class to calculate similarity between query and bases.
    Currently, it supports dot product and cosine similarity.
    """

    @staticmethod
    def calc_sim_matrix(
        querys: torch.FloatTensor,
        bases: torch.FloatTensor,
        metric: str = "dot",
        eps=1e-8,
    ) -> torch.FloatTensor:
        """Calculate similarity matrix between querys and bases using the specified metric.
        e.g. (2, 64), (3, 64) -> (2, 3)
        """

        assert (
            querys.dim() == 2 and bases.dim() == 2
        ), "querys and bases should be 2D tensors."
        assert (
            querys.shape[1] == bases.shape[1]
        ), "querys and bases should have the same embedding dimension."

        sim_func = SimilarityMetric.get_sim_matrix_func(metric)
        sim_matrix = (
            sim_func(querys, bases, eps)
            if metric == "cosine"
            else sim_func(querys, bases)
        )
        return sim_matrix

    @staticmethod
    def get_sim_matrix_func(
        metric: str,
    ) -> Callable[[torch.FloatTensor, torch.FloatTensor], torch.FloatTensor]:
        """Get the similarity function based on the specified metric."""
        if metric == "dot":
            return SimilarityMetric.calc_sim_matrix_dot
        elif metric == "cosine":
            return SimilarityMetric.calc_sim_matrix_cosine
        elif metric == "euclidean":
            return SimilarityMetric.calc_sim_matrix_eucl
        else:
            raise ValueError(f"Unsupported metric: {metric}")

    @staticmethod
    def calc_sim_matrix_eucl(
        querys: torch.FloatTensor, bases: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Calculate euclidean similarity between querys and bases."""
        sim_matrix = -torch.cdist(querys, bases)
        return sim_matrix

    @staticmethod
    def calc_sim_matrix_cosine(
        querys: torch.FloatTensor, bases: torch.FloatTensor, eps=1e-8
    ) -> torch.FloatTensor:
        """Calculate cosine similarity between querys and bases."""
        # Avoid dividing by zero (or extremely small norms) which leads to NaNs/Infs
        # Clamp the norms with a small epsilon before division.
        query_norm = querys / querys.norm(dim=1, keepdim=True).clamp(min=eps)
        bases_norm = bases / bases.norm(dim=1, keepdim=True).clamp(min=eps)
        sim_matrix = torch.matmul(query_norm, bases_norm.T)
        return sim_matrix

    @staticmethod
    def calc_sim_matrix_dot(
        querys: torch.FloatTensor, bases: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Calculate dot product similarity between querys and bases."""
        sim_matrix = torch.matmul(querys, bases.T)
        return sim_matrix

    #  -------

    @staticmethod
    def calc_sim_batch(
        ques_embs: torch.FloatTensor,
        ls_doc_embs: torch.FloatTensor,
        metric: str = "dot",
        eps=1e-8,
    ) -> torch.FloatTensor:
        """Calculate similarity in batch.
        e.g. (2, 64), (2, 10, 64) -> (2, 10)
        """
        assert (
            ques_embs.dim() == 2 and ls_doc_embs.dim() == 3
        ), "querys should be 2D tensor and bases should be 3D tensor."
        assert (
            ques_embs.shape[1] == ls_doc_embs.shape[2]
        ), "querys and bases should have the same embedding dimension."
        assert (
            ques_embs.shape[0] == ls_doc_embs.shape[0]
        ), "querys and bases should have the same batch size."

        sim_func = SimilarityMetric.get_sim_batch_func(metric)
        sim_matrix = (
            sim_func(ques_embs, ls_doc_embs, eps)
            if metric == "cosine"
            else sim_func(ques_embs, ls_doc_embs)
        )
        return sim_matrix

    @staticmethod
    def get_sim_batch_func(
        metric: str,
    ) -> Callable[[torch.FloatTensor, torch.FloatTensor], torch.FloatTensor]:
        """Get the similarity function based on the specified metric."""
        if metric == "dot":
            return SimilarityMetric.calc_sim_batch_dot
        elif metric == "cosine":
            return SimilarityMetric.calc_sim_batch_cosine
        elif metric == "euclidean":
            return SimilarityMetric.calc_sim_batch_eucl
        else:
            raise ValueError(f"Unsupported metric: {metric}")

    @staticmethod
    def calc_sim_batch_eucl(
        ques_embs: torch.FloatTensor, ls_doc_embs: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Calculate similarity in batch.
        e.g. (2, 64), (2, 10, 64) -> (2, 10)"""

        # cdist does not support batch, we need to calculate it manually
        # sim_matrix = -torch.cdist(ques_embs, ls_doc_embs)
        ques_embs_expanded = ques_embs.unsqueeze(1)  # (2, 1, 64)
        sim_matrix = -torch.norm(ques_embs_expanded - ls_doc_embs, dim=2)  # (2, 10)
        return sim_matrix

    @staticmethod
    def calc_sim_batch_cosine(
        ques_embs: torch.FloatTensor, ls_doc_embs: torch.FloatTensor, eps=1e-8
    ) -> torch.FloatTensor:
        """Calculate similarity in batch.
        e.g. (2, 64), (2, 10, 64) -> (2, 10)"""

        # Avoid dividing by zero (or extremely small norms) which leads to NaNs/Infs
        # Clamp the norms with a small epsilon before division.

        # (2, 64)
        ques_norm = ques_embs / ques_embs.norm(dim=1, keepdim=True).clamp(min=eps)

        # (2, 10, 64)
        ls_doc_norm = ls_doc_embs / ls_doc_embs.norm(dim=2, keepdim=True).clamp(min=eps)

        # (2, 10)
        sim_matrix = torch.matmul(
            ques_norm.unsqueeze(1), ls_doc_norm.transpose(1, 2)
        ).squeeze(1)
        return sim_matrix

    @staticmethod
    def calc_sim_batch_dot(
        ques_embs: torch.FloatTensor, ls_doc_embs: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Calculate similarity in batch.
        e.g. (2, 64), (2, 10, 64) -> (2, 10)"""
        sim_matrix = torch.matmul(
            ques_embs.unsqueeze(1), ls_doc_embs.transpose(1, 2)
        ).squeeze(1)
        return sim_matrix


def hash_doc(doc_title: str = "", doc_text: str = "") -> str:
    r"""
    Generate a hash for the document based on its title and text.
    Currently, the format `{title}\n{text}` of document is consistent with the LLM prompt.

    TODO could find a faster non-cryptographic hash function
    """
    return hashlib.md5((f"{doc_title}\n{doc_text}").encode("utf-8")).hexdigest()


def append_dicts_to_csv(file_path: str | Path, data_dicts: list[dict]):
    """Append dicts to csv file. If the file is empty, write header using the keys of data_dicts.
    if the file is not empty, the first line of the file must be the header.
    and the keys of data_dicts must be the same as the header in the file.
    e.g. data_dicts=[{"a": 1, "b": 2}, {"a": 3, "b": 4}] and the header is ["a", "b"]
    """
    if not data_dicts:
        return  # Return if the list is empty

    # Create the file and directory if not exist
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a+", newline="", encoding="utf-8") as csv_file:
        if csv_file.tell() == 0:
            # The file is empty, write header
            fieldnames = data_dicts[0].keys()
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
        else:
            # The file is not empty, get the header first and then write
            csv_file.seek(0)  # Move the cursor to the start of the file
            fieldnames = csv.DictReader(csv_file).fieldnames  # Read the header
            csv_file.seek(0, 2)  # Move the cursor to the end of the file
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writerows(data_dicts)


REG_REMOVE_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")
REG_REMOVE_EXTRA_SPACE = re.compile(r"\s+")
REG_REMOVE_ARTICLES = re.compile(r"\b(a|an|the)\b")


def is_cand_ans_correct(
    cand_ans: str, groundtrue_anss: list[str], exact_match: bool = True
):
    """
    Check if the candidate answer is correct.
    """

    # reg_remove_whitespace = re.compile(r"^\s+|\s+$")
    def normalize_answer(s: str):
        """Lower text and remove punctuation, articles and extra whitespace."""
        s = s.lower()
        s = REG_REMOVE_PUNCT.sub(" ", s)
        s = REG_REMOVE_ARTICLES.sub("", s)
        s = REG_REMOVE_EXTRA_SPACE.sub(" ", s)
        # s = reg_remove_whitespace.sub("", s)
        s = s.strip()
        return s

    normalized_cand_ans = normalize_answer(cand_ans)
    groundtrue_anss = [normalize_answer(ans) for ans in groundtrue_anss]
    if normalized_cand_ans == "":
        return False

    if exact_match:
        # return any(normalized_cand_ans == ans for ans in groundtrue_anss)
        return normalized_cand_ans in groundtrue_anss

    raise NotImplementedError("Only exact match is implemented for now.")


class StoppableThread(threading.Thread):
    """Thread class with a stop() method. The thread itself has to check
    regularly for the stopped() condition."""

    def __init__(self, *args, **kwargs):
        super(StoppableThread, self).__init__(*args, **kwargs)
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def stopped(self):
        return self._stop_event.is_set()


def timer_and_error_handler(timeout=None):
    """A decorator to set timeout for a function. Return the result, execution time and error.
    If the function is not finished in the given time, it will be stopped.
    If the function raises an exception, the exception will be caught and returned,
    result will be None.
    Usage example:
    ```python
    @timer_and_error_handler(timeout=10)
    def func(a,b):
        return a+b

    result, execution_time, error = func(1,2)


    def existed_func(a,b):
        return a+b

    new_exsited_func = timer_and_error_handler(timeout=10)(existed_func)
    result, execution_time, error = func(1,2)
    ```
    """

    def decorator(func):
        @functools.wraps(func)  # keep the original function's name and docstring
        def wrapper(
            *args, **kwargs
        ) -> tuple[None | Any, float, None | TimeoutError | MemoryError | Exception]:
            result = [None]
            execution_time = [None]
            error = [None]
            start_time = time.time()

            def target():
                try:
                    # start_time = time.time()
                    result[0] = func(*args, **kwargs)
                    # end_time = time.time()
                    # execution_time[0] = end_time - start_time
                except MemoryError as e:
                    error[0] = e
                except TimeoutError as e:
                    error[0] = e
                except Exception as e:
                    error[0] = e

            # windows can not use `signal` library. Use threading instead.
            # https://stackoverflow.com/questions/52779920/why-is-signal-sigalrm-not-working-in-python-on-windows
            # signal.signal(signal.SIGALRM, _timeout_handler)

            thread = StoppableThread(target=target)
            thread.start()
            thread.join(timeout)

            if thread.is_alive():  # timeout
                # _timeout_handler(func, timeout)
                logging.warning(
                    "Function `%s` execution timed out after %d seconds.",
                    func.__name__,
                    timeout,
                )
                error[0] = TimeoutError("TimeoutError")
                # stop the thread after timeout
                thread.stop()

            end_time = time.time()
            execution_time[0] = end_time - start_time
            return result[0], execution_time[0], error[0]

        return wrapper

    return decorator


_thread_data = threading.local()

class Timer:
    recorder = {}

    def __init__(self, name, verbose=False, logger=None):
        self.name = name
        self.logger = logger or logging.getLogger(__name__)
        self.start = None
        self.verbose = verbose

    def __enter__(self):
        # 初始化当前线程的计数（如果不存在）
        if not hasattr(_thread_data, 'nested_count'):
            _thread_data.nested_count = 0
            
        _thread_data.nested_count += 1
        self.nested_count = _thread_data.nested_count # 同步到实例变量以便使用
        
        self.start = time.perf_counter()
        if self.verbose:
            self.logger.info(f"{'-' * self.nested_count} Starting {self.name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        end = time.perf_counter()
        self.duration = end - self.start
        self.recorder[self.name] = self.duration

        if self.verbose:
            self.logger.info(
                f"{'-' * self.nested_count} Finished {self.name}. Time: {self.duration:.2f}s"
            )
        
        # 减少当前线程的计数
        _thread_data.nested_count -= 1


def print_trainable_parameters(model: nn.Module):
    """
    Prints the number and size of trainable parameters in the model.
    """
    trainable_params = 0
    trainable_params_size = 0
    all_param = 0
    all_param_size = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        all_param_size += param.element_size() * param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            trainable_params_size += param.element_size() * param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )

    # MB
    print(
        f"trainable params size: {trainable_params_size / (1024 * 1024):.2f} MB || all params size: {all_param_size / (1024 * 1024):.2f} MB"
    )


def divide_into_three(n: int) -> tuple[int, int, int]:
    """
    Divide a int number into 3 int number, whose values are close and sum up to raw number.
    e.g. 3 -> (1, 1, 1) , 4 -> (2, 1, 1) , 5 -> (2, 2, 1)
    """
    base = n // 3
    remainder = n % 3
    if remainder == 0:
        a = b = c = base
    elif remainder == 1:
        a = base + 1
        b = c = base
    else:
        a = b = base + 1
        c = base
    return a, b, c


def flatten_dict(d: dict[str, Any], parent_key="", sep="."):
    r"""
    {"a": {"b": 1, "c": 2}, "d": 3} -> {"a.b": 1, "a.c": 2, "d": 3}
    """
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def unflatten_dict(d: dict[str, Any], sep="."):
    r"""
    {"a.b": 1, "a.c": 2, "d": 3} -> {"a": {"b": 1, "c": 2}, "d": 3}
    """
    result = {}
    for k, v in d.items():
        keys = k.split(sep)
        d = result
        for key in keys[:-1]:
            d = d.setdefault(key, {})
        d[keys[-1]] = v
    return result


if __name__ == "__main__":
    cand_anss = [
        "I don't know.",
        "Australian politician.",
        "Clerk and merchant.",
        "Actor.",
        "Federal MP.",
        "Politician.",
        "Solicitor and merchant.",
    ]
    groundtrue_anss = [
        "politician",
        "political leader",
        "political figure",
        "polit.",
        "pol",
    ]
    print([is_cand_ans_correct(a, groundtrue_anss) for a in cand_anss])
