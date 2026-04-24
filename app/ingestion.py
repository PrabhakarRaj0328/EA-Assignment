import os
import logging
from pathlib import Path
from typing import List, Tuple
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.vectorstore import get_vectorstore, add_documents_to_store, get_collection_stats

logger = logging.getLogger(__name__)


def load_documents(docs_dir: str = "docs/") -> List[Document]:
    """Load all Markdown and text files from the docs directory."""
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        logger.error(f"Docs directory {docs_dir} not found!")
        return []
    
    logger.info(f"Loading documents from {docs_dir}...")
    
    # Use TextLoader for both .md and .txt (lightweight and reliable)
    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.*",
        loader_cls=TextLoader,
        show_progress=True,
        use_multithreading=False,   # Safer on Windows
        loader_kwargs={"encoding": "utf-8"}
    )
    docs = loader.load()
    
    logger.info(f"Loaded {len(docs)} raw documents")
    return docs


def split_documents(documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """Split documents into chunks using Recursive strategy optimized for technical content."""
    logger.info(f"Splitting {len(documents)} documents (chunk_size={chunk_size}, overlap={chunk_overlap})...")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "## ", "### ", "```", " ", ""],
        is_separator_regex=False
    )
    
    chunks = splitter.split_documents(documents)
    
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        if "source" not in chunk.metadata:
            chunk.metadata["source"] = "unknown"
    
    logger.info(f"Created {len(chunks)} chunks")
    return chunks


def ingest_documents(docs_dir: str = "docs/", persist_dir: str = "./chroma_db", 
                     chunk_size: int = 1000, chunk_overlap: int = 200) -> Tuple[int, int]:
    logger.info("=== Starting Document Ingestion Pipeline ===")
    
    raw_docs = load_documents(docs_dir)
    if not raw_docs:
        logger.warning("No documents found to ingest.")
        return 0, 0
    
    chunks = split_documents(raw_docs, chunk_size, chunk_overlap)
    num_added = add_documents_to_store(chunks, persist_dir)
    
    stats = get_collection_stats(persist_dir)
    logger.info(f"Ingestion complete. Total chunks in store: {stats['total_chunks']}")
    
    return len(raw_docs), num_added


def ingest_from_uploaded_files(file_paths: List[str], persist_dir: str = "./chroma_db") -> Tuple[int, int]:
    logger.info(f"Ingesting {len(file_paths)} uploaded files...")
    all_chunks = []
    
    for fp in file_paths:
        path = Path(fp)
        if not path.exists():
            continue
        
        loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = path.name
        
        chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)
        all_chunks.extend(chunks)
    
    if all_chunks:
        add_documents_to_store(all_chunks, persist_dir)
        return len(file_paths), len(all_chunks)
    return 0, 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    num_docs, num_chunks = ingest_documents()
    print(f"Initial ingestion: {num_docs} docs -> {num_chunks} chunks")
