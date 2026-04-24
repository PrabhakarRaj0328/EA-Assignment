import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

# Singleton pattern for vectorstore
_vectorstore: Optional[Chroma] = None
_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        logger.info("Loading embedding model: all-MiniLM-L6-v2 (local, 384 dims)")
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings

def get_vectorstore(persist_dir: str = "./chroma_db") -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        embeddings = get_embeddings()
        logger.info(f"Initializing Chroma vectorstore at {persist_dir}")
        _vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name="technical_docs"
        )
        count = _vectorstore._collection.count()
        if count == 0:
            logger.warning("Vectorstore is empty! Run ingestion first.")
        else:
            logger.info(f"Vectorstore loaded with {count} chunks")
    return _vectorstore

def add_documents_to_store(documents: List[Document], persist_dir: str = "./chroma_db") -> int:
    """Add new documents to the vectorstore (auto-persists in modern Chroma)."""
    vectorstore = get_vectorstore(persist_dir)
    vectorstore.add_documents(documents)
    logger.info(f"Added {len(documents)} chunks to vectorstore")
    return len(documents)

def get_collection_stats(persist_dir: str = "./chroma_db") -> dict:
    vectorstore = get_vectorstore(persist_dir)
    collection = vectorstore._collection
    count = collection.count()
    if count > 0:
        results = collection.get(include=["metadatas"])
        sources = set()
        for meta in results["metadatas"]:
            if meta and "source" in meta:
                sources.add(meta["source"])
        return {
            "total_chunks": count,
            "unique_sources": len(sources),
            "sources": sorted(list(sources))
        }
    return {"total_chunks": 0, "unique_sources": 0, "sources": []}

def reset_vectorstore(persist_dir: str = "./chroma_db"):
    global _vectorstore
    if os.path.exists(persist_dir):
        import shutil
        shutil.rmtree(persist_dir)
    _vectorstore = None
    logger.info("Vectorstore reset")