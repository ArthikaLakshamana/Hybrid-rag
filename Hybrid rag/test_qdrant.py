from retrieval.dense_search import DenseRetriever

retriever=DenseRetriever()
print(
    "collection exists:",
    retriever.client.collection_exists("documents"),
)
retriever.client.close()
