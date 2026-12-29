
import os

from uuid import uuid5, NAMESPACE_URL
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

load_dotenv()


class DenseRetriever:

    def __init__(self):

        self.collection_name = os.getenv(
            "COLLECTION_NAME",
            "documents",
        )

        qdrant_path = os.getenv(
            "QDRANT_PATH",
            "./qdrant_data",
        )

        self.client = QdrantClient(
            path=qdrant_path
        )

        if not self.client.collection_exists(
            self.collection_name
        ):

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=384,
                    distance=Distance.COSINE
                ),
            )

    def add_documents(
        self,
        chunks: list[dict],
        vectors: list[list[float]],
    ):

        points = []

        for chunk, vector in zip(chunks, vectors):

            unique_text = (
                f'{chunk["source"]}:'
                f'{chunk["page"]}:'
                f'{chunk["chunk_index"]}:'
                f'{chunk["text"]}'
            )

            point_id = str(
                uuid5(NAMESPACE_URL, unique_text)
            )

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=chunk,
                )
            )

        if points:

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

    # IMPORTANT: This method must be outside add_documents()

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
    ) -> list[dict]:

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        ).points

        documents = []

        for result in results:

            documents.append(
                {
                    "text": result.payload["text"],
                    "source": result.payload["source"],
                    "page": result.payload["page"],
                    "score": result.score,
                }
            )

        return documents

    def close(self):
        self.client.close()
