
import os
import re
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from dotenv import load_dotenv

load_dotenv()

QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_data")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "documents")
PAYLOAD_TEXT_FIELD = os.getenv("PAYLOAD_TEXT_FIELD", "text")


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


class SparseRetriever:
    """BM25-based sparse retrieval from chunks stored in Qdrant."""

    def __init__(self):
        self.client = QdrantClient(path=QDRANT_PATH)
        self.documents = []
        self.document_ids = []
        self.metadata = []
        self.bm25 = None

        self.load_documents()

    def load_documents(self):
        """Load all document chunks from Qdrant."""

        points = []
        offset = None

        while True:
            batch, offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            points.extend(batch)

            if offset is None:
                break

        for point in points:
            payload = point.payload or {}
            text = payload.get(PAYLOAD_TEXT_FIELD)

            if not isinstance(text, str) or not text.strip():
                continue

            self.documents.append(text)
            self.document_ids.append(str(point.id))
            self.metadata.append(payload)

        if not self.documents:
            raise ValueError(
                f"No text chunks found in Qdrant collection "
                f"'{COLLECTION_NAME}'. Check collection and payload field."
            )

        tokenized_documents = [
            tokenize(doc) for doc in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        print(
            f"Loaded {len(self.documents)} chunks into BM25."
        )

    def search(self, query: str, top_k: int = 5):
        """Retrieve relevant chunks using BM25."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        tokenized_query = tokenize(query)

        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True
        )

        results = []

        for idx in ranked_indices:

            if len(results) >= top_k:
                break

            if scores[idx] <= 0:
                continue

            results.append({
                "id": self.document_ids[idx],
                "text": self.documents[idx],
                "score": float(scores[idx]),
                "metadata": self.metadata[idx]
            })

        return results

    def close(self):
        """Close Qdrant client."""
        self.client.close()
