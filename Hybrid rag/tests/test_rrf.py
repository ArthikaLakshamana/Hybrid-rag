from retrieval.rrf import reciprocal_rank_fusion
def test_rrf():
    dense_results=[
        {
            "id": "A",
            "text": "Chunk A",
            "score": 0.95
        },
        {
            "id": "B",
            "text": "Chunk B",
            "score": 0.90   
        },
        {
            "id": "C",
            "text": "Chunk c",
            "score": 0.85
        }
    ]

    sparse_results=[
        {
            "id": "B",
            "text": "Chunk B",
            "score": 8.5
        },
        {
            "id": "C",
            "text": "Chunk C",
            "score": 6.2
        },
        {
            "id": "D",
            "text": "Chunk D",
            "score": 4.1
        }
    ]

    results=reciprocal_rank_fusion(
        [dense_results, sparse_results],
        top_k=3
    )
    assert len(results) == 3
    assert results[0]["id"] == "B"
    print("\nRRF Results:")

    for result in results:
        print(
            result["id"],
            result["score"]
        )



