import os

from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

load_dotenv()

class EmbeddingModel:

    def __init__(self):
        model_name = os.getenv(
            "EMBEDDING_MODEL",
            "BAAI/bge-small-en-v1.5"
        )

        print("loading embedding model:", model_name)

        self.model = SentenceTransformer(model_name)

    def embed_documents(
            self,
            texts: list[str],
    ) -> list[list[float]]:

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return vectors.tolist()

    def embed_query(
            self,
            query: str,

    ) -> list[float]:

        query_text = (
            "Represent this sentence for searching relevent passages: " + query
        )

        vector = self.model.encode(

            query_text,
            normalize_embeddings=True,
        )

        return vector.tolist()