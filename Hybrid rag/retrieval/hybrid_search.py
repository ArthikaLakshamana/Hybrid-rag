
from retrieval.sparse_search import SparseRetriever
from retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    """Combines dense and sparse retrieval using RRF."""

    def __init__(self, dense_search_fn, sparse_retriever=None):
        # Store the injected dense search function
        self.dense_search = dense_search_fn

        # Initialize sparse retriever
        self.sparse_retriever = (
            sparse_retriever if sparse_retriever is not None
            else SparseRetriever()
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10
    ):
        """Perform hybrid retrieval."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError(
                "top_k and candidate_k must be positive"
            )

        # Dense retrieval
        dense_results = self.dense_search(
            query=query,
            top_k=candidate_k
        )

        # Sparse retrieval
        sparse_results = self.sparse_retriever.search(
            query=query,
            top_k=candidate_k
        )

        # Reciprocal Rank Fusion
        hybrid_results = reciprocal_rank_fusion(
            result_lists=[
                dense_results,
                sparse_results
            ]
        )

        return hybrid_results[:top_k]

    def close(self):
        if self.sparse_retriever is not None:
            self.sparse_retriever.close()
