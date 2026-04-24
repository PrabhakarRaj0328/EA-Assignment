import os
import logging
from typing import List, TypedDict, Optional, Literal, Annotated
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode  # not needed here
import json

from app.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)

# --- LLM Setup ---
def get_llm(temperature: float = 0.0):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set. Please set it in .env or environment.")
    return ChatGroq(
        model="llama-3.3-70b-versatile",  # Fast, high quality, good for structured
        temperature=temperature,
        groq_api_key=api_key,
        max_tokens=1024
    )

# --- State Definition ---
class GraphState(TypedDict):
    question: str
    rewritten_question: Optional[str]
    documents: List[Document]
    relevant_documents: List[Document]
    generation: str
    retries: int
    max_retries: int
    query_type: Optional[str]
    sources: List[dict]  # For final response: [{"source": , "content_snippet": , "relevance": }]

# --- Structured Output Models ---
class QueryAnalysisOutput(BaseModel):
    rewritten_query: str = Field(..., description="Improved version of the question optimized for semantic search. Add synonyms, clarify ambiguity, make it more specific.")
    query_type: Literal["conceptual", "how-to", "troubleshooting", "api-reference", "general"] = Field(..., description="Classify the query intent to guide retrieval and generation.")

class DocumentGrade(BaseModel):
    document_index: int = Field(..., description="Index of the document in the retrieved list (0-based)")
    relevance: Literal["relevant", "irrelevant"] = Field(..., description="Is this chunk relevant to answering the question?")
    reasoning: str = Field(..., description="Brief explanation (1 sentence) why it is or isn't relevant.")

class GradeOutput(BaseModel):
    grades: List[DocumentGrade] = Field(..., description="List of grades, one per retrieved document, in same order.")

class GenerationOutput(BaseModel):
    answer: str = Field(..., description="Clear, concise answer grounded ONLY in the provided context. Do not hallucinate.")
    citations: List[str] = Field(..., description="List of source filenames or identifiers used, e.g. ['fastapi_overview.md', 'langgraph_rag_patterns.md']")

# --- Prompts ---
QUERY_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert technical query rewriter and classifier for a RAG system.
Your goal is to improve retrieval quality for technical documentation questions.

Rewrite the user's question to be optimal for vector similarity search:
- Expand acronyms and add relevant technical synonyms.
- Make it more specific and complete.
- If it's vague, add context from common technical knowledge (e.g., Python web frameworks).
- Keep the core intent.

Also classify the query type:
- conceptual: What is X? Explain concept.
- how-to: How do I do Y?
- troubleshooting: Why is Z failing? Fix error.
- api-reference: Details on specific class/method.
- general: Other.

Respond ONLY with valid JSON matching the schema."""),
    ("human", "Original question: {question}")
])

DOCUMENT_GRADING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a strict document relevance grader for a technical RAG system.
You will receive a user question and a list of retrieved document chunks (with their index).

For EACH chunk, decide:
- "relevant": The chunk contains information that directly helps answer the question (even partially).
- "irrelevant": The chunk is off-topic, too generic, or does not contain useful info for this specific question.

Be conservative: only mark "relevant" if it would contribute to a high-quality answer.
Provide a short reasoning for each.

Output valid JSON only."""),
    ("human", """Question: {question}

Retrieved Chunks:
{documents_text}

Grade all {num_docs} documents now.""")
])

GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful technical documentation assistant.
Answer the user's question using ONLY the provided context from the technical documents.
- Be accurate, concise, and cite sources inline using [Source: filename] or numbered citations.
- If the context is insufficient, say "I don't have enough information in the indexed docs to answer this fully."
- Structure the answer clearly with bullet points or steps when appropriate.
- Never invent facts or code that isn't in the context.

Context:
{context}

Question: {question}"""),
    ("human", "Generate the final answer with citations.")
])

# --- Node Functions ---

def query_analysis_node(state: GraphState) -> dict:
    """Node 1: Analyze and rewrite query + classify type."""
    logger.info(f"Query Analysis for: {state['question'][:80]}...")
    llm = get_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(QueryAnalysisOutput)
    
    chain = QUERY_ANALYSIS_PROMPT | structured_llm
    try:
        result: QueryAnalysisOutput = chain.invoke({"question": state["question"]})
        logger.info(f"Rewritten: {result.rewritten_query[:60]}... | Type: {result.query_type}")
        return {
            "rewritten_question": result.rewritten_query,
            "query_type": result.query_type,
            "retries": state.get("retries", 0)
        }
    except Exception as e:
        logger.error(f"Query analysis failed: {e}")
        # Fallback: use original
        return {
            "rewritten_question": state["question"],
            "query_type": "general",
            "retries": state.get("retries", 0)
        }

def retrieval_node(state: GraphState) -> dict:
    """Node 2: Retrieve top-k chunks from vectorstore."""
    query = state.get("rewritten_question") or state["question"]
    logger.info(f"Retrieving for query: {query[:60]}...")
    
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}  # Top 5, grading will filter
    )
    
    docs = retriever.invoke(query)
    logger.info(f"Retrieved {len(docs)} chunks")
    
    # Add initial sources metadata (will be filtered later)
    sources = []
    for i, doc in enumerate(docs):
        sources.append({
            "source": doc.metadata.get("source", f"chunk_{i}"),
            "content_snippet": doc.page_content[:200] + "...",
            "relevance": "pending"
        })
    
    return {
        "documents": docs,
        "sources": sources,
        "relevant_documents": []  # Will be populated by grading
    }

def document_grading_node(state: GraphState) -> dict:
    """Node 3: Self-corrective grading. LLM judges relevance of each chunk."""
    logger.info("Document Grading node running...")
    if not state.get("documents"):
        return {"relevant_documents": [], "sources": state.get("sources", [])}
    
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(GradeOutput)
    
    # Prepare documents text for prompt (limit length)
    docs_text = ""
    for i, doc in enumerate(state["documents"]):
        source = doc.metadata.get("source", "unknown")
        content = doc.page_content[:600]  # Truncate for prompt
        docs_text += f"\n--- Document {i} (Source: {source}) ---\n{content}\n"
    
    chain = DOCUMENT_GRADING_PROMPT | structured_llm
    try:
        result: GradeOutput = chain.invoke({
            "question": state.get("rewritten_question") or state["question"],
            "documents_text": docs_text,
            "num_docs": len(state["documents"])
        })
        
        relevant_docs = []
        updated_sources = state.get("sources", []).copy()
        
        for grade in result.grades:
            idx = grade.document_index
            if 0 <= idx < len(state["documents"]):
                doc = state["documents"][idx]
                if grade.relevance == "relevant":
                    relevant_docs.append(doc)
                    if idx < len(updated_sources):
                        updated_sources[idx]["relevance"] = "relevant"
                else:
                    if idx < len(updated_sources):
                        updated_sources[idx]["relevance"] = "irrelevant"
        
        logger.info(f"Grading complete: {len(relevant_docs)}/{len(state['documents'])} relevant")
        return {
            "relevant_documents": relevant_docs,
            "sources": updated_sources
        }
    except Exception as e:
        logger.error(f"Grading failed: {e}. Falling back to all documents as relevant.")
        return {
            "relevant_documents": state["documents"],
            "sources": state.get("sources", [])
        }

def generation_node(state: GraphState) -> dict:
    """Node 4: Generate final answer using relevant context + citations."""
    logger.info("Generation node running...")
    relevant_docs = state.get("relevant_documents", [])
    if not relevant_docs:
        return {
            "generation": "I don't have enough relevant information in the technical documentation to answer this question accurately. Please try rephrasing or check if the documents have been ingested properly.",
            "sources": state.get("sources", [])
        }
    
    # Build context string
    context = "\n\n".join([
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in relevant_docs
    ])
    
    llm = get_llm(temperature=0.3)
    structured_llm = llm.with_structured_output(GenerationOutput)
    
    chain = GENERATION_PROMPT | structured_llm
    try:
        result: GenerationOutput = chain.invoke({
            "context": context[:8000],  # Safety for token limit
            "question": state.get("rewritten_question") or state["question"]
        })
        
        # Enhance sources with final relevant ones
        final_sources = []
        seen_sources = set()
        for doc in relevant_docs:
            src = doc.metadata.get("source", "unknown")
            if src not in seen_sources:
                seen_sources.add(src)
                final_sources.append({
                    "source": src,
                    "relevance": "relevant",
                    "content_snippet": doc.page_content[:150] + "..."
                })
        
        logger.info(f"Generated answer with {len(final_sources)} unique sources")
        return {
            "generation": result.answer,
            "sources": final_sources
        }
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        # Fallback simple generation
        answer = f"Based on the retrieved documentation: {relevant_docs[0].page_content[:500]}..."
        return {"generation": answer, "sources": state.get("sources", [])}

def rewrite_query_node(state: GraphState) -> dict:
    """Fallback node: Rewrite query more aggressively for re-retrieval."""
    logger.info(f"Rewrite Query (retry #{state.get('retries', 0) + 1})")
    current_retries = state.get("retries", 0) + 1
    
    # More aggressive rewrite prompt (could be separate LLM call, but simple append for demo)
    original = state["question"]
    rewritten = f"{original} (technical details, examples, best practices, code snippets if applicable)"
    
    return {
        "rewritten_question": rewritten,
        "retries": current_retries,
        "documents": [],  # Clear previous
        "relevant_documents": [],
        "sources": []
    }

def fallback_node(state: GraphState) -> dict:
    """Final fallback when retries exhausted."""
    logger.info("Fallback: No relevant documents after retries.")
    return {
        "generation": "I'm sorry, but after multiple attempts, I couldn't find sufficiently relevant information in the indexed technical documentation to provide a reliable answer. This might be because the topic isn't covered in the current corpus or the query is too specific. Try broadening your question or ingesting more documents.",
        "sources": [],
        "retries": state.get("retries", 0)
    }

# --- Conditional Edge Logic ---
def should_continue_after_grading(state: GraphState) -> str:
    """Decide routing after document grading."""
    relevant = state.get("relevant_documents", [])
    retries = state.get("retries", 0)
    max_retries = state.get("max_retries", 2)
    
    if len(relevant) > 0:
        logger.info("Routing to Generation (relevant docs found)")
        return "generate"
    elif retries < max_retries:
        logger.info(f"Routing to Rewrite (no relevant docs, retry {retries + 1}/{max_retries})")
        return "rewrite"
    else:
        logger.info("Routing to Fallback (max retries reached)")
        return "fallback"

# --- Build the Graph ---
def build_rag_graph(max_retries: int = 2):
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("query_analysis", query_analysis_node)
    workflow.add_node("retrieve", retrieval_node)
    workflow.add_node("grade_documents", document_grading_node)
    workflow.add_node("generate", generation_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("fallback", fallback_node)
    
    # Define edges
    workflow.set_entry_point("query_analysis")
    workflow.add_edge("query_analysis", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    
    # Conditional from grade_documents
    workflow.add_conditional_edges(
        "grade_documents",
        should_continue_after_grading,
        {
            "generate": "generate",
            "rewrite": "rewrite_query",
            "fallback": "fallback"
        }
    )
    
    # After rewrite, go back to retrieve (self-corrective loop)
    workflow.add_edge("rewrite_query", "retrieve")
    
    # End nodes
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback", END)
    
    # Compile with recursion limit to prevent infinite loops (safety)
    graph = workflow.compile()
    graph.max_recursion_limit = 10  # Safety net
    
    logger.info("LangGraph RAG workflow compiled successfully with self-corrective loop.")
    return graph

# Global graph instance (lazy loaded)
_rag_graph = None

def get_rag_graph(max_retries: int = None):
    global _rag_graph
    if _rag_graph is None:
        if max_retries is None:
            max_retries = int(os.getenv("MAX_RETRIES", "2"))
        _rag_graph = build_rag_graph(max_retries=max_retries)
    return _rag_graph
