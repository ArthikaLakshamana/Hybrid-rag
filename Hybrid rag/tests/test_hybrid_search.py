from retrieval.hybrid_search import HybridRetriever
class MockSparseRetriever:
    def search(self, query, top_k):
        return[
            {
                "id": "B",
                "text": "BERT is a languge model",
                "score": 8.5
            },
            {
                "id": "C",
                "text": "NLP uses transformer models",
                "score": 6.2
            }
        ]
    def close(self):
        pass

def mock_dense_search(query,top_k):
    return[
        {
            "id": "a",
            "text": "Machine learning uses algorithms",
            "score": 0.95
        },
        {
            "id": "B",
            "text": "BERT is a languge model",
            "score": 0.90
        }
    ]

def test_hybrid_retrieval():
    sparse=MockSparseRetriever()
    retriever=HybridRetriever(
        dense_search_fn=mock_dense_search,
        sparse_retriever=sparse
    )

    results=retriever.search(
        query="What is BERT?",
        top_k=3,
        candidate_k=5
    )

    assert isinstance(results, list)
    assert len(results) == 3
    assert results[0]["id"] == "B"

    print("\nHybrid Retrieval Results:")

    for result in results:
        print(
            f"ID: {result['id']}",
            f"RRF Score: {result['score']:.6f}"
        )

    retriever.close()