import os
from dotenv import load_dotenv
from ollama import chat
from ingestion.embeddings import EmbeddingModel
from retrieval.dense_search import DenseRetriever
from generation.prompt import create_rag_prompt
load_dotenv()

def answer_question(question: str) -> dict:
    print("Generating query embedding...")
    embedding_model=EmbeddingModel()
    query_vector=embedding_model.embed_query(question)
    print("Retrieving relevant documents...")
    retriever=DenseRetriever()

    try:
        results=retriever.search(
          query_vector=query_vector,
          limit=5,  
        )
    finally:
        retriever.client.close()

    if not results:
        return{
            "answer": "I could not find any relevant information in the documents",
            "sources": [],  
        }

    print("Building context...")
    context_parts=[]
    for result in results:
        context_parts.append(
            f"""
source: {result["source"]}
page: {result["page"]}
content: {result["text"]}
"""
        )

    context="\n\n".join(context_parts)
    prompt=create_rag_prompt(
        question=question,
        context=context,
    )

    print("Sending prompt to Ollama...")

    model_name=os.getenv(
        "OLLAMA_MODEL",
        "qwen2.5:3b",
    )

    response=chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
    )

    answer=response.message.content
    sources=[
        {
            "source": result["source"],
            "page": result["page"],
        }
        for result in results
    ]

    return{
        "answer": answer,
        "sources": sources,
    }

