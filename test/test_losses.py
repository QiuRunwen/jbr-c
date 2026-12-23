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
import torch

from losses import InfoNCELoss, LikelihoodLoss


class TestInfoNCELoss(unittest.TestCase):

    def test_forward(self):
        """
        Test the forward method of InfoNCELoss.
        """

        loss_fn = InfoNCELoss()

        sim_scores = torch.tensor([[1, 0, 0.5]], dtype=torch.float32)
        loss = loss_fn.forward(sim_scores=sim_scores)
        self.assertAlmostEqual(loss.item(), 0.6802696706417346)

        sim_scores1 = torch.tensor([[1, 2, 3]], dtype=torch.float32)
        self.assertGreater(loss_fn(sim_scores1).item(), 0)
        sim_scores2 = torch.tensor([[3, 2, 1]], dtype=torch.float32)
        self.assertGreater(loss_fn(sim_scores1).item(), loss_fn(sim_scores2).item())


class TestLikelihoodLoss(unittest.TestCase):

    def test_forward(self):
        """
        Test the forward method of LikelihoodLoss.
        """
        topk = 2
        loss_fn = LikelihoodLoss(topk=topk)

        sim_scores = torch.tensor([[1, 3, 2]], dtype=torch.float32)
        loss = loss_fn.forward(sim_scores=sim_scores)
        # torch.float32 not as precise as np.float32
        # it will return -2.720867872238159
        self.assertAlmostEqual(loss.item(), 2.7208676, places=6)

        sim_scores = torch.tensor([[1, 3, 2]], dtype=torch.float64)
        self.assertAlmostEqual(loss_fn(sim_scores).item(), 2.720867651962603)

        sim_scores1 = torch.tensor([[1, 2, 3]], dtype=torch.float32)
        self.assertGreater(loss_fn(sim_scores1).item(), 0)
        sim_scores2 = torch.tensor([[3, 2, 1]], dtype=torch.float32)
        self.assertGreater(loss_fn(sim_scores1).item(), loss_fn(sim_scores2).item())


if __name__ == "__main__":
    unittest.main()
