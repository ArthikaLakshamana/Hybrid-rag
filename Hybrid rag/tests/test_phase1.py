from ingestion.chunker import create_chunks
from retrieval.dense_search import DenseRetriever
def test_chunker_preserves_metadata():
    pages=[
        {"text":"Machine learing is useful." * 100,
         "page": 1,
         "source": "sample.pdf",}
    ]

    chunks=create_chunks(
        pages,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1
    assert chunks[0]["source"] == "sample.pdf"
    assert chunks[0]["page"] == 1

def test_qdrant_insert_and_search(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "QDRANT_PATH",
        str(tmp_path),
    )

    monkeypatch.setenv(
        "COLLECTION_NAME",
        "test_documents",
    )

    retriever = DenseRetriever()
    try:
        chunks=[
            {
                "text": "Python is a programming language",
                "source": "test.pdf",
                "page": 1,
                "chunk_index": 0,
            }
        ]

        vector=[0.1]*384
        retriever.add_documents(
            chunks=chunks,
            vectors=[vector],
        )
        results=retriever.search(
            query_vector=vector,
            limit=1,
        )

        assert len(results) == 1
        assert(
            results[0]["text"]=="Python is a programming language"
        )

    finally:
        retriever.close()
