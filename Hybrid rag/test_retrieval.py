from ingestion.embeddings import EmbeddingModel
from retrieval.dense_search import DenseRetriever
embedding_model=EmbeddingModel()
retriever=DenseRetriever()

try:
    question="What is the main topic of the document?"
    query_vector=embedding_model.embed_query(question)
    results=retriever.search(
        query_vector=query_vector,
        limit=5,
    )

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Score:", result["score"])
        print("Source:", result["source"])
        print("Page:", result["page"])
finally:
    retriever.client.close()

