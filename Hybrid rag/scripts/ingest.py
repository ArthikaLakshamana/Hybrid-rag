from ingestion.parser import extract_text_from_pdf
from ingestion.chunker import create_chunks
from ingestion.embeddings import EmbeddingModel
from retrieval.dense_search import DenseRetriever

def ingest_pdf(pdf_path: str):
    print("Step1: Extracting PDF text...")
    pages=extract_text_from_pdf(pdf_path)
    print("Pages extracted:", len(pages))
    print("Step2: Creating chunks...")
    chunks=create_chunks(pages)
    print("Chunks created:", len(chunks))

    if not chunks:
        print("No text found in PDF.")
        return
    print("Step3: Generating Embeddings...")
    embedding_model=EmbeddingModel()
    texts=[
        chunk["text"]
        for chunk in chunks
    ]

    vectors=embedding_model.embed_documents(texts)
    print("Embeddings generated:", len(vectors))
    print("Step4: Storing vectors in Qdrant...")
    retriever=DenseRetriever()

    try:
        retriever.add_documents(
            chunks=chunks,
            vectors=vectors,
        )
    finally:
        retriever.client.close()
    print("PDF ingestion completed successfully!")
if __name__ == "__main__":
    ingest_pdf("data/pdfs/sample.pdf")

