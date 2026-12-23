import torch
import torch.nn as nn
from util import patch_call
from abc import ABC, abstractmethod


class Loss(ABC, nn.Module):
    @abstractmethod
    def forward(self, *args, **kwargs):
        pass


class KLLoss(Loss):
    """
    Custom KL divergence loss function for REPLUG.
    Calculate KL divergence loss between relevance scores and generation scores.
    Similarity score need to softmax to be relevance scores.
    Generation score need to softmax, though it might not be proper probability.
    """

    def __init__(self, sim_temp: float = 1.0, gen_temp: float = 1.0):
        super().__init__()
        self.sim_temp = sim_temp
        self.gen_temp = gen_temp
        self.kldiv_loss = nn.KLDivLoss(reduction="batchmean")

    def forward(self, sim_scores: torch.FloatTensor, doc_scores: torch.FloatTensor):
        """sim_scores: (batch_size, topk), doc_scores: (batch_size, topk), gen_scores is doc_scores."""
        sim_scores = sim_scores / self.sim_temp
        doc_scores = doc_scores / self.gen_temp
        a = torch.log_softmax(sim_scores, dim=-1)
        b = torch.softmax(doc_scores, dim=-1)
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html
        # a must be log probabilities
        # b could be probabilities, or manually set log probabilities and set log_target=True
        res = self.kldiv_loss(a, b)
        return res

    # for type hint of nn.Module.__call__
    # https://github.com/pytorch/pytorch/issues/74746
    @patch_call(forward)
    def __call__(self): ...


class InfoNCELoss(Loss):
    """
    Custom loss function for DPR.
    Calculate loss for the given question and documents. DPR method: negative log likelihood of the correct document.
    Each traning instance: `q, d^+, d^-_1, d^-_2, ..., d^-_n`.
    Loss = -log( e^sim(q, d^+) / ( e^sim(q, d^+) + sum_i e^(sim(q,d^-_i)) ) )
    The first document in `documents` is considered the positive document (d^+), and the rest are negative documents (d^-_i).
    """

    def __init__(self):
        super().__init__()

    def forward(self, sim_scores: torch.FloatTensor):
        """sim_scores: (batch_size, topk)"""

        # pos_score = torch.exp(sim_scores[0])  # e^sim(q, d^+)
        # neg_scores = torch.exp(sim_scores[1:])
        # loss = -torch.log(pos_score / (pos_score + torch.sum(neg_scores)))
        # return loss

        # sacrifice a little bit efficiency to deal with inf by torch
        # return -torch.log_softmax(sim_scores, dim=0)[0]

        # support batch
        # sim_scores: (batch_size, topk)
        return torch.mean(-torch.log_softmax(sim_scores, dim=-1)[:, 0])

    # for type hint of nn.Module.__call__
    # https://github.com/pytorch/pytorch/issues/74746
    @patch_call(forward)
    def __call__(self): ...


class LikelihoodLoss(Loss):
    """
    Custom loss function for Listwise Learning-to-Rank likelihood method.
    Each training instance: `q, d_1, d_2, ..., d_n`, where `d_i` is the i-th most relevant document.
    Loss =  product_i=1^k { e^sim(q, d_i) / ( sum_j=i^n e^sim(q, d_j) ) }
    Loss = -log(Loss)

    The documents should be sorted by their ground truth ranks in descending order,
    i.e., the first document is the most relevant.

    TODO corner cases that two documents have the same rank, which is not handled here.
    """

    def __init__(self, topk: int = None):
        super().__init__()
        self.topk = topk

    def forward(self, sim_scores: torch.FloatTensor):
        """sim_scores: (batch_size, topk)"""
        topk = self.topk if self.topk is not None else sim_scores.shape[1]
        assert (
            0 < topk <= sim_scores.shape[1]
        ), f"topk should be in range (0, {sim_scores.shape[1]}], but got {topk}."

        # # for numerical stability, we sacrifice a little bit efficiency
        # # by calculating the log in the loop
        # # instead of calculating the log at the end
        # loss = torch.zeros(1, dtype=sim_scores[0].dtype, device=sim_scores.device)
        # for i in range(topk):
        #     # numerator = torch.exp(sim_scores[i])
        #     # denominator = torch.sum(torch.exp(sim_scores[i:]))
        #     # loss -= torch.log(numerator / denominator)
        #     loss -= torch.log_softmax(sim_scores[i:], dim=0)[0]

        # # loss = -torch.log(loss)
        # return loss

        # support batch
        # sim_scores: (batch_size, topk)

        loss = torch.zeros(
            sim_scores.shape[0], dtype=sim_scores.dtype, device=sim_scores.device
        )
        for i in range(topk):
            loss -= torch.log_softmax(sim_scores[:, i:], dim=-1)[:, 0]

        return torch.mean(loss)

    # for type hint of nn.Module.__call__
    # https://github.com/pytorch/pytorch/issues/74746
    @patch_call(forward)
    def __call__(self): ...


LOSS_CLASSES = {
    "kl": KLLoss,
    "infonce": InfoNCELoss,
    "likelihood": LikelihoodLoss,
}


def get_loss(name: str, **kwargs) -> Loss:
    if name in LOSS_CLASSES:
        return LOSS_CLASSES[name](**kwargs)
    else:
        raise ValueError(f"Unsupported loss type: {name}")
