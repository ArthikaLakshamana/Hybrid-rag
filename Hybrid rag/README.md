# Hybrid RAG with Reranking

An enterprise-focused **Retrieval-Augmented Generation (RAG)** system designed to improve document retrieval accuracy and generate context-aware, reliable answers from enterprise documents.

## Overview

This system combines semantic search and keyword-based retrieval to identify relevant information from enterprise documents and generate grounded responses using Large Language Models (LLMs).

## Key Features

- Document ingestion and preprocessing (PDF, DOCX, TXT, HTML).
- Text chunking and embedding generation.
- Dense retrieval using vector search.
- Sparse retrieval using BM25.
- Hybrid search using Reciprocal Rank Fusion (RRF).
- Cross-encoder-based document reranking.
- Context-aware LLM response generation.
- Source citations and grounded answers.
- Retrieval and generation evaluation.
- Performance monitoring and optimization.

## Technology Stack

Built using Python, FastAPI, Qdrant, BM25, BGE/E5 embedding models, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, GPT/Gemini/Llama, RAGAS/DeepEval, Langfuse, and Docker.

## Evaluation Metrics

The system focuses on retrieval and generation quality using Recall@K, Precision@K, Mean Reciprocal Rank (MRR), Normalized Discounted Cumulative Gain (NDCG), Faithfulness, Answer Relevancy, and latency measurements.