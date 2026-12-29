from ingestion.embeddings import EmbeddingModel

embedding_model = EmbeddingModel()

texts = [
    "python is a programming language.",
    "Machine learning uses data to learn patterns."
    "Artificial intelligence enables machines to perform tasks that typically require human intelligence."
]

vectors = embedding_model.embed_documents(texts)

print("Number of vectors:", len(vectors))

print("vector dimensions:", len(vectors[0]))

query_vector = embedding_model.embed_query(
    "What is machine learning?"
)

print("Query dimensions:", len(query_vector))

