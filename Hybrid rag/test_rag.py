from generation.rag_pipeline import answer_question
question="What is the document about?"
result=answer_question(question)
print("\n========ANSWER========")
print(result["answer"])
print("\n========SOURCES=======")
for source in result["sources"]:
    print(
        source["source"],
        "page:",
        source["page"],
    )
