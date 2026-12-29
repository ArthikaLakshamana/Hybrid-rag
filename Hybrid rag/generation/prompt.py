def create_rag_prompt(
        question: str,
        context: str,
)-> str:

    prompt=f"""
You are a helpful question-answering assistant.

Answer the user's question using only the
information provided in the context.

If the answer is not available in the context,
say that you do not have enough information.

Do not invent facts.

Do not invent sources.

context:
{context}

Question:
{question}

Answer:
"""
    return prompt
