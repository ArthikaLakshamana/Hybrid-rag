import os
import streamlit as st
from scripts.ingest import ingest_pdf
from generation.rag_pipeline import answer_question
st.set_page_config(
    page_title="Basic RAG Application"
)

st.title("PDF Question Answering System")
st.write("Upload a PDF, then ask questions about its content")
uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file is not None:
    if st.button("Ingest PDF"):
        os.makedirs(
            "data/pdfs",
            exist_ok=True,
        )

        pdf_path=os.path.join(
            "data/pdfs",
            uploaded_file.name,
        )

        with open(pdf_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        with st.spinner("Processing PDF..."):
            ingest_pdf(pdf_path)

        st.success("PDF ingested successfully!")

st.divider()

question=st.text_input(
    "Ask a question about PDF"
)

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a question")
    else:
        with st.spinner("Generating answer..."):
            result=answer_question(question)
        st.subheader("Answer")
        st.write(result["answer"])
        st.subheader("Sources")
        for source in result["sources"]:
            st.write(
                f'{source["source"]} - page {source["page"]}'
            )