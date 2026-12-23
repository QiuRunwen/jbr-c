import torch

from util import SimilarityMetric


class ANNIndex:
    """
    A class to represent an approximate nearest neighbor index.
    Currently, it is using brute force search for simplicity.
    In the future, it can be replaced with more efficient implementations like FAISS or Annoy.
    For bruteforce, FAISS is slower than current implementations.
    """

    def __init__(self, name: str = "bruteforce", metric: str = "dot"):
        self.name = name
        self.metric = metric
        self.data: torch.FloatTensor = None  # shape: (n_docs, embedding_dim)
        self.index = None  # Placeholder for the actual index implementation

        if self.metric == "dot":
            self.calc_sim_func = SimilarityMetric.calc_sim_matrix_dot
        elif self.metric == "cosine":
            self.calc_sim_func = SimilarityMetric.calc_sim_matrix_cosine
        elif self.metric == "euclidean":
            self.calc_sim_func = SimilarityMetric.calc_sim_matrix_eucl
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

    def build(self, data: torch.FloatTensor):
        """
        Build the index from the provided data.
        """
        if data is None or data.dim() != 2:
            raise ValueError(
                "data should be a 2D tensor of shape (n_docs, embedding_dim)."
            )

        if self.name == "bruteforce":
            self.data = data
            self.index = True  # Placeholder for the actual index building logic
        else:
            raise ValueError(f"Unsupported ANN index type: {self.name}")

    def search(
        self, querys: torch.FloatTensor, n_neighbors: int = 5
    ) -> tuple[torch.IntTensor, torch.FloatTensor]:
        """
        Search the index for the nearest neighbors of the query.

        Args:
            query (torch.FloatTensor): The query tensor of shape (batch_size, embedding_dim).
            n_neighbors (int): The number of nearest neighbors to return.

        Returns the indices of the nearest neighbors and their similarity scores.
        """
        if self.index is None:
            raise ValueError("No index found. Please `build` first.")

        if querys.shape[1] != self.data.shape[1]:
            raise ValueError(
                f"Query shape {querys.shape} does not match data shape {self.data.shape}."
            )

        querys = querys.to(self.data.device)

        def _search(query):
            # sim_matrix = SimilarityMetric.calc_sim(query, self.data, metric=self.metric)
            sim_matrix = self.calc_sim_func(query, self.data)

            # PyTorch tensors do not directly support negative strides in slicing
            # ground = torch.argsort(sim_matrix, axis=1)[:, ::-1][:, :n_neighbors]
            ground = torch.argsort(sim_matrix, axis=1).flip(dims=[1])[:, :n_neighbors]

            sim_scores = torch.gather(sim_matrix, 1, ground)
            return ground, sim_scores

        # emperically dicide whether to chunk the question embeddings
        if querys.shape[0] * self.data.shape[0] <= 1e9:
            ground, sim_scores = _search(querys)
        else:
            n_chunks = querys.shape[0] // 64 + 1
            chunks = torch.chunk(querys, n_chunks, dim=0)
            results = []
            for chunk in chunks:
                ground, sim_scores = _search(chunk)
                results.append((ground, sim_scores))
            ground, sim_scores = zip(*results)
            ground = torch.cat(ground, dim=0)
            sim_scores = torch.cat(sim_scores, dim=0)

        return ground, sim_scores
