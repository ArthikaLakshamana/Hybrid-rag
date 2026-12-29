from retrieval.sparse_search import SparseRetriever

def test_sparse_retrieval():
    retriever=SparseRetriever()
    try:
        query="BERT language model"
        results=retriever.search(
            query=query,
            top_k=3
        )

        assert isinstance(results, list)
        assert len(results) <= 3

        if results:
            assert "id" in results[0]
            assert "text" in results[0]
            assert "score" in results[0]
            assert result[0]["score"] > 0

        print("\nBM25 Results:")
        for result in results:
            print(result)

    finally:
        retriever.client.close()

    