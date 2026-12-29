from ingestion.parser import extract_text_from_pdf

from ingestion.chunker import create_chunks

pages = extract_text_from_pdf(
    "data/pdfs/sample.pdf"
)

chunks = create_chunks(pages)

print("Total chunks:", len(chunks))

for chunk in chunks[:3]:

    print("\n----------------")

    print("source:", chunk["source"])

    print("page:", chunk["page"])

    print("chunk_index:", chunk["chunk_index"])

    print("text:", chunk["text"])

    print("length:", len(chunk["text"]))


