from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_chunks(
        pages: list[dict],
        chunk_size: int = 700,
        chunk_overlap: int = 120,
) -> list[dict]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = []

    for page in pages:

        pages_chunks = splitter.split_text(
            page["text"]
        )

        for chunk_index, chunk_text in enumerate(pages_chunks):

            chunks.append(
                {
                   "text": chunk_text,
                   "page": page["page"],
                   "source": page["source"],
                   "chunk_index": chunk_index,
                }
            )

        return chunks
