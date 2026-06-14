"""
FAISS‑based retrieval bank for retinal fundus embeddings.

The implementation follows the architecture constraints from ``CLAUDE.md``:

* All tensor‑to‑FAISS conversions explicitly detach, move to CPU, convert to
  NumPy, enforce contiguous memory and ``float32`` dtype (rule #2).
* Shape information is documented in docstrings and inline comments (rule #4).
* The class supports two index types – ``IndexFlatL2`` for exact search and
  ``IndexIVFFlat`` for larger datasets (requires training).
* Metadata for each embedding is stored in a parallel ``list``; retrieval
  returns the associated metadata alongside distances and IDs.
* Robust error handling validates dimensions, training state (for IVF) and
  non‑empty inputs, raising informative ``ValueError`` exceptions.
"""

from __future__ import annotations

import numpy as np
import torch
from typing import List, Dict, Any, Tuple, Optional

# FAISS import – provide a clear message if the library is missing.
try:
    import faiss
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "faiss (or faiss‑cpu) is required for RetinalMemoryBank. Install via "
        "`pip install faiss-cpu`."
    ) from e


class RetinalMemoryBank:
    """Memory bank that stores retinal image embeddings and enables K‑NN search.

    Parameters
    ----------
    embedding_dim : int
        Dimensionality of the vectors (e.g., 768 or 1024).
    index_type : str, optional
        Either ``"flat"`` for exact L2 search or ``"ivf"`` for an inverted
        file index. Default is ``"flat"``.
    nlist : int, optional
        Number of Voronoi cells for the IVF index (ignored for ``"flat"``).
        Typical values are 100–1000 depending on the dataset size.

    Attributes
    ----------
    dim : int
        Embedding dimension (as provided).
    index : faiss.Index
        Underlying FAISS index.
    metadata : List[Dict[str, Any]]
        Parallel list holding per‑vector metadata (e.g., label, case_id).
    """

    def __init__(self, embedding_dim: int, index_type: str = "flat", nlist: int = 100) -> None:
        self.dim = embedding_dim
        self.index_type = index_type.lower()
        self.metadata: List[Dict[str, Any]] = []

        if self.index_type == "flat":
            # Exact L2 search – no training required.
            self.index = faiss.IndexFlatL2(self.dim)
        elif self.index_type == "ivf":
            # Inverted file index – requires a coarse quantizer and training.
            # ``faiss.IndexFlatL2`` acts as the quantizer for IVF.
            quantizer = faiss.IndexFlatL2(self.dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_L2)
        else:
            raise ValueError(
                f"Unsupported index_type '{index_type}'. Use 'flat' or 'ivf'."
            )

    # ---------------------------------------------------------------------
    # Helper: Convert a torch tensor to a contiguous float32 NumPy array.
    # ---------------------------------------------------------------------
    @staticmethod
    def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
        """Detach a tensor, move to CPU, convert to ``float32`` NumPy.

        Input shape: ``[N, C]`` where ``C == self.dim``.
        Output shape: ``[N, C]`` ``np.float32`` contiguous array.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")
        # Detach from graph, ensure CPU, cast to float32, and guarantee contiguity.
        return np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.float32))

    # ---------------------------------------------------------------------
    # Add embeddings to the index.
    # ---------------------------------------------------------------------
    def add_embeddings(
        self,
        embeddings: torch.Tensor,
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add a batch of embeddings to the FAISS index.

        Parameters
        ----------
        embeddings : torch.Tensor
            Tensor of shape ``[N, dim]`` containing the vectors to store.
        metadata : list of dict, optional
            Metadata corresponding to each embedding (same length ``N``). If
            ``None``, placeholder empty dicts are stored.

        Raises
        ------
        ValueError
            If the embedding dimension does not match ``self.dim`` or if the IVF
            index has not been trained yet.
        """
        # Validate shape.
        if embeddings.dim() != 2 or embeddings.size(1) != self.dim:
            raise ValueError(
                f"Embeddings must have shape [N, {self.dim}]; received {list(embeddings.shape)}"
            )
        # Convert to NumPy for FAISS.
        np_embeddings = self._tensor_to_numpy(embeddings)  # shape [N, dim]
        if np_embeddings.size == 0:
            raise ValueError("Cannot add an empty embedding array.")
        # IVF must be trained before adding.
        if self.index_type == "ivf" and not self.index.is_trained:
            raise ValueError(
                "IVF index is not trained. Call 'train_index' with training data before adding embeddings."
            )
        # Add embeddings to the FAISS index.
        self.index.add(np_embeddings)
        # Store metadata – ensure we have an entry per vector.
        if metadata is None:
            metadata = [{} for _ in range(embeddings.shape[0])]
        if len(metadata) != embeddings.shape[0]:
            raise ValueError(
                "Length of metadata list must match number of embeddings being added."
            )
        self.metadata.extend(metadata)

    # ---------------------------------------------------------------------
    # Train IVF index (optional helper).
    # ---------------------------------------------------------------------
    def train_index(self, training_embeddings: torch.Tensor) -> None:
        """Train an IVF index using provided embeddings.

        Parameters
        ----------
        training_embeddings : torch.Tensor
            Tensor of shape ``[N, dim]`` used to learn the coarse quantizer.
        """
        if self.index_type != "ivf":
            raise RuntimeError("train_index is only applicable for IVF indices.")
        if training_embeddings.dim() != 2 or training_embeddings.size(1) != self.dim:
            raise ValueError(
                f"Training embeddings must have shape [N, {self.dim}]; got {list(training_embeddings.shape)}"
            )
        np_train = self._tensor_to_numpy(training_embeddings)
        if np_train.size == 0:
            raise ValueError("Training embeddings array is empty.")
        self.index.train(np_train)

    # ---------------------------------------------------------------------
    # Search the index.
    # ---------------------------------------------------------------------
    def search(
        self,
        query: torch.Tensor,
        k: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray, List[List[Dict[str, Any]]]]:
        """Search the memory bank for the *k* nearest neighbours of ``query``.

        Parameters
        ----------
        query : torch.Tensor
            Tensor of shape ``[B, dim]`` – each row is a query vector.
        k : int, optional
            Number of nearest neighbours to retrieve (default ``5``).

        Returns
        -------
        distances : np.ndarray
            Array of shape ``[B, k]`` containing L2 distances.
        indices : np.ndarray
            Array of shape ``[B, k]`` with the integer IDs of the retrieved
            vectors (relative to the order they were added).
        retrieved_metadata : list of list of dict
            ``retrieved_metadata[i][j]`` corresponds to the metadata of the
            ``j``‑th neighbour for the ``i``‑th query.

        Raises
        ------
        ValueError
            If the query dimension mismatches ``self.dim`` or if the index is
            not trained (IVF case) or if ``k`` is non‑positive.
        """
        if query.dim() != 2 or query.size(1) != self.dim:
            raise ValueError(
                f"Query must have shape [B, {self.dim}]; received {list(query.shape)}"
            )
        if k <= 0:
            raise ValueError("Parameter k must be a positive integer.")
        if self.index_type == "ivf" and not self.index.is_trained:
            raise ValueError("IVF index is not trained – cannot perform search.")
        # Convert query to NumPy.
        np_query = self._tensor_to_numpy(query)  # shape [B, dim]
        if np_query.size == 0:
            raise ValueError("Query array is empty.")
        # Perform the search.
        distances, indices = self.index.search(np_query, k)  # both [B, k]
        # Gather metadata for each retrieved index.
        retrieved_metadata: List[List[Dict[str, Any]]] = []
        for row in indices:
            row_meta: List[Dict[str, Any]] = []
            for idx in row:
                # FAISS returns -1 for empty slots when the index holds fewer
                # than k vectors; map those to an empty dict.
                if idx < 0 or idx >= len(self.metadata):
                    row_meta.append({})
                else:
                    row_meta.append(self.metadata[idx])
            retrieved_metadata.append(row_meta)
        return distances, indices, retrieved_metadata


# -------------------------------------------------------------------------
# Simple command‑line sanity check.
# -------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import random
    import string

    parser = argparse.ArgumentParser(description="Test RetinalMemoryBank insertion and search.")
    parser.add_argument("--dim", type=int, default=768, help="Embedding dimension.")
    parser.add_argument("--num", type=int, default=100, help="Number of dummy vectors to add.")
    parser.add_argument("--k", type=int, default=5, help="Top‑K results to retrieve.")
    parser.add_argument(
        "--index-type",
        choices=["flat", "ivf"],
        default="flat",
        help="FAISS index type.",
    )
    args = parser.parse_args()

    device = torch.device("cpu")
    # Create random embeddings.
    embeddings = torch.randn(args.num, args.dim, device=device)
    # Generate simple metadata – e.g., case ID and a random label.
    def rand_str(N=6):
        return "".join(random.choice(string.ascii_uppercase) for _ in range(N))
    meta = [{"case_id": f"case_{i}", "label": rand_str()} for i in range(args.num)]

    # Instantiate the memory bank.
    bank = RetinalMemoryBank(embedding_dim=args.dim, index_type=args.index_type)

    if args.index_type == "ivf":
        # For IVF we train on a subset of the data (here, the same data).
        bank.train_index(embeddings)

    bank.add_embeddings(embeddings, metadata=meta)

    # Query with a few new random vectors.
    query = torch.randn(3, args.dim, device=device)
    dists, idxs, md = bank.search(query, k=args.k)
    print("=== Search Results ===")
    for i, (dist_row, idx_row, meta_row) in enumerate(zip(dists, idxs, md)):
        print(f"Query {i}:")
        for rank, (dist, idx, m) in enumerate(zip(dist_row, idx_row, meta_row), start=1):
            print(f"  {rank}. idx={idx}, dist={dist:.4f}, meta={m}")
