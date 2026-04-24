# Embeddings and Vector Stores for RAG

Embeddings are dense vector representations of text that capture semantic meaning. They enable similarity search in RAG systems by finding chunks closest in vector space to the query embedding.

## Popular Embedding Models

- **OpenAI text-embedding-3-small / ada-002**: High quality, 1536 dims, paid API.
- **Sentence-Transformers (Hugging Face)**: Local, free. `all-MiniLM-L6-v2` (384 dims, fast, good for semantic search), `all-mpnet-base-v2` (768 dims, higher quality).
- **Cohere, Voyage, Google**: Specialized for retrieval.

**Choice for this project**: `sentence-transformers/all-MiniLM-L6-v2` — excellent balance of speed, quality, and zero API cost. Runs locally with ~80MB model.

## Chunking Strategy

Before embedding, split documents into chunks:

- **RecursiveCharacterTextSplitter**: Default for most cases. Splits on paragraphs, sentences, words. `chunk_size=800-1200`, `chunk_overlap=150-250` recommended for technical docs.
  - Why: Preserves code blocks, lists, and headings better than naive split. Overlap helps maintain context across boundaries.
- **MarkdownTextSplitter**: For .md files, respects headers, code fences.
- **SemanticChunker**: Uses embeddings to split at natural topic boundaries (more advanced, higher cost).

**Our Strategy**: RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]). This provides good context for LLM while keeping chunks manageable (avoids token limits in context window).

## Vector Stores

- **ChromaDB**: Open-source, embedded (no server), persistent, great for prototyping and small-medium corpora. Supports metadata filtering, similarity search.
- **FAISS**: Facebook AI Similarity Search, very fast in-memory or on-disk, excellent for large scale but less features than Chroma for metadata.
- **Pinecone, Weaviate, Qdrant, Milvus**: Production vector DBs with cloud hosting, filtering, hybrid search.

**Our Choice**: ChromaDB with persistent directory `./chroma_db`. Simple, local, no extra services. Collections store documents + embeddings + metadata (source, chunk_id, etc.).

## Ingestion Pipeline

1. Load docs (MarkdownLoader, TextLoader, or WebBaseLoader for URLs).
2. Split with chosen splitter.
3. Embed each chunk.
4. Add to vector store with metadata: `{"source": filename, "chunk": i}`.
5. Persist.

Example code snippet:

```python
from langchain_community.document_loaders import DirectoryLoader, MarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = DirectoryLoader("docs/", glob="*.md", loader_cls=MarkdownLoader).load()
chunks = splitter.split_documents(docs)
vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
```

## Retrieval

```python
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
docs = retriever.invoke(query)
```

For advanced: MMR (Maximal Marginal Relevance) for diversity: `search_type="mmr"`.

## Why This Matters for Self-Corrective RAG

Good embeddings + chunking ensure high recall in retrieval. The grading node then filters precision. Poor chunking leads to irrelevant or fragmented context, causing grading to fail more often and triggering rewrites.

## Resources

- MTEB Leaderboard for embedding model benchmarks.
- LangChain chunking docs.
- ChromaDB documentation.
