import os
import logging
import uuid
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import json
from datetime import datetime
from pathlib import Path

from app.models import (
    QueryRequest, QueryResponse, IngestResponse, 
    DocumentsResponse, DocumentInfo, FeedbackRequest, FeedbackResponse
)
from app.graph import get_rag_graph, GraphState
from app.vectorstore import get_vectorstore, get_collection_stats, reset_vectorstore
from app.ingestion import ingest_documents, ingest_from_uploaded_files

# Load env
load_dotenv()

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("rag-assistant")

# Feedback storage (simple file-based for demo)
FEEDBACK_FILE = Path("feedback.jsonl")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: Ensure vectorstore is populated, compile graph."""
    logger.info("=== RAG Technical Documentation Assistant Starting ===")
    
    # Check if vectorstore has data, if not, run initial ingestion
    stats = get_collection_stats()
    if stats["total_chunks"] == 0:
        logger.info("Vectorstore empty. Running initial ingestion from docs/...")
        try:
            num_docs, num_chunks = ingest_documents()
            logger.info(f"Initial ingestion complete: {num_docs} docs, {num_chunks} chunks")
        except Exception as e:
            logger.error(f"Initial ingestion failed: {e}")
    else:
        logger.info(f"Vectorstore ready with {stats['total_chunks']} chunks from {stats['unique_sources']} sources.")
    
    # Warm up the graph (compiles it)
    _ = get_rag_graph()
    logger.info("LangGraph workflow ready.")
    
    yield
    logger.info("Shutting down RAG Assistant...")

app = FastAPI(
    title="RAG Technical Documentation Assistant",
    description="Self-corrective LangGraph RAG system for technical docs. Supports query, ingest, feedback.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for potential frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {
        "message": "RAG Technical Documentation Assistant API",
        "endpoints": ["/query", "/ingest", "/documents", "/feedback", "/health"],
        "docs": "/docs (Swagger UI)"
    }

@app.get("/health")
async def health():
    stats = get_collection_stats()
    return {
        "status": "healthy",
        "vectorstore_chunks": stats["total_chunks"],
        "unique_sources": stats["unique_sources"],
        "graph_ready": True
    }

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """Submit a question to the RAG system. Returns answer with sources and citations."""
    try:
        graph = get_rag_graph()
        
        # Initial state
        initial_state: GraphState = {
            "question": request.question,
            "rewritten_question": None,
            "documents": [],
            "relevant_documents": [],
            "generation": "",
            "retries": 0,
            "max_retries": int(os.getenv("MAX_RETRIES", "2")),
            "query_type": None,
            "sources": []
        }
        
        # Run the graph
        logger.info(f"Processing query: {request.question[:80]}...")
        final_state = graph.invoke(initial_state)
        
        # Prepare response
        answer = final_state.get("generation", "No answer generated.")
        sources = final_state.get("sources", [])
        query_type = final_state.get("query_type", "general")
        retries = final_state.get("retries", 0)
        
        # Simple confidence heuristic
        confidence = "high" if len(sources) >= 2 and retries == 0 else \
                     "medium" if len(sources) >= 1 else "low"
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            query_type=query_type,
            retries=retries,
            confidence=confidence
        )
        
    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal error processing query: {str(e)}")

@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(
    files: List[UploadFile] = File(None),
    urls: str = Form(None)  # Comma-separated URLs as form field (simple)
):
    """
    Ingest new documents.
    - Upload .md or .txt files (multipart/form-data, field name 'files')
    - Or provide 'urls' form field with comma-separated URLs (will fetch text content)
    """
    added_files = 0
    added_chunks = 0
    
    try:
        # Handle file uploads
        if files:
            saved_paths = []
            upload_dir = Path("docs/uploads")
            upload_dir.mkdir(exist_ok=True)
            
            for file in files:
                if not file.filename.lower().endswith((".md", ".txt", ".markdown")):
                    logger.warning(f"Skipping unsupported file: {file.filename}")
                    continue
                
                file_path = upload_dir / file.filename
                with open(file_path, "wb") as f:
                    content = await file.read()
                    f.write(content)
                saved_paths.append(str(file_path))
                added_files += 1
            
            if saved_paths:
                _, chunks = ingest_from_uploaded_files(saved_paths)
                added_chunks += chunks
                logger.info(f"Ingested {added_files} uploaded files -> {chunks} chunks")
        
        # Handle URLs (basic text fetch, for HTML/MD)
        if urls:
            import requests
            from bs4 import BeautifulSoup  # Optional, but may not be installed? Wait, check later.
            url_list = [u.strip() for u in urls.split(",") if u.strip()]
            for url in url_list:
                try:
                    resp = requests.get(url, timeout=10, headers={"User-Agent": "RAG-Assistant/1.0"})
                    resp.raise_for_status()
                    
                    # Simple text extraction
                    if "html" in resp.headers.get("content-type", ""):
                        soup = BeautifulSoup(resp.text, "html.parser")
                        text = soup.get_text(separator="\n", strip=True)[:10000]  # Limit
                    else:
                        text = resp.text[:10000]
                    
                    # Save as temp md
                    temp_path = Path("docs/uploads") / f"url_{uuid.uuid4().hex[:8]}.md"
                    temp_path.parent.mkdir(exist_ok=True)
                    temp_path.write_text(f"# Content from {url}\n\n{text}")
                    
                    _, chunks = ingest_from_uploaded_files([str(temp_path)])
                    added_chunks += chunks
                    added_files += 1
                    logger.info(f"Fetched and ingested URL: {url}")
                except Exception as url_err:
                    logger.error(f"Failed to fetch {url}: {url_err}")
        
        if added_files == 0:
            raise HTTPException(status_code=400, detail="No valid files or URLs provided.")
        
        return IngestResponse(
            message=f"Successfully ingested {added_files} document(s)",
            documents_added=added_files,
            chunks_created=added_chunks
        )
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents", response_model=DocumentsResponse)
async def list_documents():
    """List all indexed documents and chunk counts."""
    stats = get_collection_stats()
    
    doc_infos = []
    for source in stats["sources"]:
        # Count chunks per source (approximate, since we don't store counts easily)
        doc_infos.append(DocumentInfo(
            source=source,
            chunk_count=0,  # Would need more complex query for exact per-source count
            last_updated=None
        ))
    
    # For simplicity, return total; in real would aggregate properly
    return DocumentsResponse(
        total_documents=stats["unique_sources"],
        total_chunks=stats["total_chunks"],
        documents=doc_infos
    )

@app.post("/feedback", response_model=FeedbackResponse)
async def feedback_endpoint(request: FeedbackRequest):
    """Submit thumbs up/down feedback on an answer. Stored for analysis."""
    feedback_id = str(uuid.uuid4())
    feedback_entry = {
        "id": feedback_id,
        "timestamp": datetime.utcnow().isoformat(),
        "rating": request.rating,
        "comment": request.comment,
        "question": request.question,
        "answer": request.answer[:500] if request.answer else None
    }
    
    # Append to JSONL file
    FEEDBACK_FILE.parent.mkdir(exist_ok=True)
    with open(FEEDBACK_FILE, "a") as f:
        f.write(json.dumps(feedback_entry) + "\n")
    
    logger.info(f"Feedback received: {request.rating} for question about '{(request.question or '')[:50]}...'")
    
    return FeedbackResponse(
        message="Thank you for your feedback! It helps improve the system.",
        feedback_id=feedback_id
    )

# Bonus: Simple reset endpoint (dev only, remove in prod)
@app.post("/dev/reset-vectorstore")
async def dev_reset():
    reset_vectorstore()
    return {"message": "Vectorstore reset. Re-ingest to populate."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
