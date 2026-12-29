def reciprocal_rank_fusion(
        result_lists,
        top_k=5,
        k=60):
    """Combine multiple ranked retrieval using RRF.
       Each result must contain:
         id
         text
         score
         metadata (optional)"""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if k < 0:
        raise ValueError("k cannot be negative.")

    fused_scores={}
    documents={}

    for results in result_lists:
        seen_in_list=set()
        for rank, result in enumerate(results, start=1):
            doc_id=str(result["id"])

            if doc_id in seen_in_list:
                continue

            seen_in_list.add(doc_id)
            rrf_score=1/(k+rank)
            fused_scores[doc_id]=(
                fused_scores.get(doc_id, 0)+rrf_score
            )

            if doc_id not in documents:
                documents[doc_id]={
                    "id": doc_id,
                    "text": result["text"],
                    "metadata": result.get("metadata", {})
                }

    ranked_documents=sorted(
        documents.values(),
        key=lambda doc: fused_scores[doc["id"]],
        reverse=True
    )

    final_results=[]
    for doc in ranked_documents[:top_k]:
        doc_id=doc["id"]
        final_results.append({
            "id":doc_id,
            "text": doc["text"],
            "score": fused_scores[doc_id],
            "metadata": doc["metadata"]
        })

    return final_results